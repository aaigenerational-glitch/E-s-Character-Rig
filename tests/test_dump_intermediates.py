"""Tests for --dump-intermediates (loop cycles 126-127).

The heavy-run dump spec (fg matte, parts pre-claim, SAM back-hair
extent) needs a producer: the flag must exist, default off, and write
the dumps when on. The SAM dump is only written when SAM refinement
actually runs and a "back hair" part exists, so the end-to-end test
runs with SAM off and asserts only the fg + pre-claim dumps.
Sheet-mode tests (cycle 127) stub BiRefNet and assert the dumps land
per view under views/<label>/ when on, and none when off.
Cycle 292 adds the SAM leg extents and the footwear priors (as the
rescue judges them) to the dump spec; the fixture produces neither
part, so the end-to-end test asserts the guards skip them.
Cycle 300 adds _dump_presanity: the parts dict just before the
anatomical-sanity trim, so a heavy run can tell whether a component
the trim deletes (cycle 299: the 998-px crown comp, attributed to
the trim by elimination) was in any part before the trim.
Cycle 303 adds _dump_precarve: the completed masks just before the
part-2 exclusivity carve, plus the three cutters, so a heavy run
can tell whether a region the carve removes (cycle 290: 23,069 px
of pre-claim leg-r in NO final layer) was in the completed mask
before the carve and covered by the leg cutter.
Cycle 354 adds the arm-zone rescue's live inputs (the claim-time
hair-guard mask, the per-candidate record of lock cover + model
agreement + outcome); the fixture reaches the rescue (2 zones
confirmed by model vote), so the end-to-end test asserts the
record's counts and outcomes.
Cycle 355 adds the structural completion's live inputs (the per-layer
hole mask -- full silhouette minus visible mask -- and the fill path
each completed layer took: flat-primary / lama / context /
context+flat); the fixture completes back hair + topwear, so the
end-to-end test asserts the record's paths and pixel counts.
Cycle 356 adds the hair-base underlay's live inputs (the hair_all
mask the flat-proto fill judged against, and the painted/kept split
of the base mask); the fixture builds a hair base, so the end-to-end
test asserts the record's counts and flat colour.
Cycle 357 adds the face cleaning's live inputs (the face_full extent
the cleaning judged against, the face_hole mask Telea inpainted, and
whether the iris-residue rebuild / flat skin fill fired); the fixture
cleans a face, so the end-to-end test asserts the record's counts.
Cycle 359 adds the claim-time regions -- one entry per line-bounded
region with its in_face fraction, the colour-rule verdicts (before /
after the trained-model override), the model vote, and the part it
was finally claimed into. Cycle 328 named this as the missing
measurement behind (19): the front view has no face layer because
its skin rides inside the 82,646-px topwear region (11.2% in-face,
below the 0.55 line), and the claim-time regions list is dumped
nowhere. The fixture claims 11 regions (face / neck / arms /
headwear / topwear / the split main hair mass / 3 in-face
pixel-wise); the sheet views form a single region each, claimed
topwear -- the record captures that per-view difference instead of
hiding it.
Cycle 361 adds the live colour-family groups the emit audit judged
by -- label, Lab proto and members per merged group, plus the 12
Lab merge distance. Cycle 333 named the live _audit_groups as the
missing measurement behind (22) (the back view's boot column, split
between leg-l and footwear-r) and cycle 338's (25) (the footwear
proto shared {footwear, hair}) is the same question: which families
merged and what proto judged a region. The single-view fixture has
three single-member groups (no merge); the sheet views merge hair +
topwear into one group, with the main hair tone surviving as the
second-tone group and their midpoint as a third hair group.
Cycle 363 adds the feature cutouts' claim-time state -- per feature
mask, how many of its pixels were already claimed by another part
when the cutout was added, and by which parts -- plus whether any
face skin region was classified at all. Cycle 340 named this as the
missing measurement behind (27): the back view ships nose/mouth/
blush cutouts parented to a face that doesn't exist, and the stored
dumps cannot tell whether those pixels were punched out of a hair
layer at feature time or were never claimed by any part. The
fixture's features are all claimed by the face part only (nose
mostly unclaimed: 7/118 px); the sheet views' features are also
claimed by topwear and back hair -- the record captures that
per-view difference instead of hiding it.
Cycle 364 adds the strand cut's decisions + the purity verdicts --
the cut counts (raw pieces, refinement, sliver merges, Gate-4
repair) and, per strand, its cut-time px, its nearest-family hair
share, and its verdict (kept / salvaged / dropped, with carved px
and core share). The strings the split already published ("hair
strands", "hair purity (strands*)") carry only counts and names, so
a heavy run could not tell which strands were cut or which verdict
each took at emit time -- the (2) hair-purity question. The
single-view fixture's line cut finds 1 separable piece, so the
vertical-bands fallback fires (6 bands, none merged, no repair)
and all 6 strands pass at hair_share 1.0; the sheet views find 0
pieces and the fallback produces no qualifying strand either, so
front hair is kept as one layer and the purity check never runs.
Cycle 365 adds the footwear rescue's per-condition evaluation +
rebuild inputs -- per side, the leg bbox/height, the prior's px /
bbox / biggest component, the four validity conditions evaluated
independently (bottom reaches the leg bottom, touches the dilated
leg, size >= 250 px, biggest component >= 55%), the rebuild zone /
dark px / boot comps, and the outcome (kept-valid / rescued /
dropped / no-prior-no-boot / skipped:no-leg). Cycle 291 named the
generic "failed the leg-adjacency test" message as the missing
measurement behind (7) (the front view's missing footwear, the
rebuild-failure mechanism left UNPROVEN in cycle 331), and cycle
292 dumped the priors + SAM leg masks the conditions judge
against -- but not the conditions themselves. The rescue is
extracted verbatim into _footwear_rescue_side so the live branches
can be unit-tested in test_split.py; the dump fixture forms no leg
parts, so both sides take the skip branch here and in both sheet
views, and the end-to-end test asserts that degenerate record.
Cycle 370 adds the underlap ring's live inputs -- per emitted
cutout, the ring px, its written median colour + family vote, and
the part median + vote the inpaint was biased from, plus how many
ring pixels the fringe repaint overwrote. Cycle 368 named ring
membership as the missing measurement behind (30) (the back
sleeve-r hair comps are repainted by the ring, identified by
elimination -- opaque, cutout, so neither fringe nor completion --
but which pixels the ring covers and why its fill votes hair while
the sleeve median votes leg is unreconstructed). The fixture
reproduces the family mismatch live: arm-l's ring median votes hair
while its part median votes skin, and arm-r's ring median votes no
family at all. The record is computed after the fringe repaint, so
the ring median is the colour actually written; only cutouts
extend_part really grew appear (back hair / topwear / neck / face
never take underlap, thin features are excluded).
Run: python tests/test_dump_intermediates.py
"""
import json
import os
import sys
import tempfile

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from amvcharsplit import split as partsplit  # noqa: E402
import test_split  # noqa: E402


def test_write_dump_mask_bool_and_float():
    tmp = tempfile.mkdtemp(prefix="amvcharsplit_dump_")
    bool_mask = np.zeros((4, 6), dtype=bool)
    bool_mask[1:3, 2:4] = True
    path = partsplit._write_dump_mask(tmp, "bool.png", bool_mask)
    arr = np.asarray(Image.open(path))
    assert arr.shape == (4, 6), arr.shape
    assert arr[0, 0] == 0 and arr[1, 2] == 255, arr
    float_mask = np.array([[0.0, 0.5, 1.0]], dtype=np.float32)
    path = partsplit._write_dump_mask(tmp, "float.png", float_mask)
    arr = np.asarray(Image.open(path))
    assert arr[0].tolist() == [0, 127, 255], arr[0].tolist()


def test_write_dump_mask_creates_subdirectory():
    tmp = tempfile.mkdtemp(prefix="amvcharsplit_dump_")
    mask = np.ones((2, 2), dtype=bool)
    path = partsplit._write_dump_mask(
        tmp, os.path.join("_dump_preclaim", "face.png"), mask)
    assert os.path.isfile(path), path


def _run_split(out, dump):
    tmp = tempfile.mkdtemp(prefix="amvcharsplit_dump_split_")
    src = test_split._draw_character(os.path.join(tmp, "char.png"))
    return partsplit.split_image(
        src, out, remove_bg=False, cut_hair=True, complete_hidden=True,
        detect_face=False, use_sam=False, dump_intermediates=dump)


def test_split_writes_intermediate_dumps_when_on():
    tmp = tempfile.mkdtemp(prefix="amvcharsplit_dump_on_")
    out = os.path.join(tmp, "result")
    manifest = _run_split(out, True)
    h, w = manifest["canvas"]["height"], manifest["canvas"]["width"]
    for name in ("_dump_fg_alpha.png", "_dump_fg.png"):
        path = os.path.join(out, name)
        assert os.path.isfile(path), path
        assert np.asarray(Image.open(path)).shape == (h, w), path
    pre = os.path.join(out, "_dump_preclaim")
    assert os.path.isdir(pre), pre
    dumped = sorted(f for f in os.listdir(pre) if f.endswith(".png"))
    assert dumped, "no pre-claim part masks dumped"
    assert "face.png" in dumped, dumped
    for f in dumped:
        assert np.asarray(Image.open(os.path.join(pre, f))).shape == (h, w)
    # Loop cycle 300: the pre-sanity dump holds the same parts dict
    # one stage earlier -- before the anatomical-sanity trim -- so
    # the two dirs must agree on which parts exist, and face.png
    # must be present in both.
    psan = os.path.join(out, "_dump_presanity")
    assert os.path.isdir(psan), psan
    dumped_psan = sorted(f for f in os.listdir(psan)
                         if f.endswith(".png"))
    assert dumped_psan == dumped, (dumped_psan, dumped)
    assert "face.png" in dumped_psan, dumped_psan
    for f in dumped_psan:
        assert np.asarray(Image.open(os.path.join(psan, f))).shape == (h, w)
    # Loop cycle 303: the pre-carve dump holds the completed masks
    # just before the part-2 exclusivity carve, plus the three
    # cutters -- so a heavy run can tell whether a region the carve
    # removes was in the completed mask and covered by its cutter.
    # Fixture (probe_cycle303_precarve.py): 8 completed masks +
    # all 3 cutters, every file canvas-shaped; each dumped mask is
    # a layer the manifest writes (the dump is a snapshot at carve
    # time, so it is a subset of the final layer list -- pieces and
    # later additions are not in it yet).
    pcar = os.path.join(out, "_dump_precarve")
    assert os.path.isdir(pcar), pcar
    dumped_pcar = sorted(f for f in os.listdir(pcar)
                         if f.endswith(".png"))
    assert dumped_pcar, "no pre-carve masks dumped"
    for name in ("_bh_cutter2.png", "_top_cutter.png",
                 "_leg_cutter.png"):
        assert name in dumped_pcar, dumped_pcar
    assert "face.png" in dumped_pcar, dumped_pcar
    layer_names = {l["name"] for l in manifest["layers"]}
    for f in dumped_pcar:
        assert np.asarray(Image.open(os.path.join(pcar, f))).shape == (h, w)
        if not f.startswith("_"):
            assert f[:-4] in layer_names, (f, layer_names)
    # Loop cycle 292: the SAM-leg and footwear-prior dumps are
    # guarded on the parts existing. The fixture has no leg or
    # footwear parts (no model masks, SAM off), so no such dump may
    # appear -- the guards must skip absent parts, not write empty
    # masks or crash. A positive end-to-end check needs a heavy run
    # with SAM + a model, like the SAM back-hair dump.
    for name in ("_dump_leg_l_sam.png", "_dump_leg_r_sam.png",
                 "_dump_footwear_l_prior.png",
                 "_dump_footwear_r_prior.png"):
        assert not os.path.exists(os.path.join(out, name)), name
    # Loop cycle 393: the (d) leg-consolidation decision record.
    # The fixture forms no leg parts, so the audit never evaluates
    # a leg and the record must be absent -- the guard must skip
    # absent legs, not write an empty record (same guard pattern
    # as the SAM-leg dumps above). A positive end-to-end check
    # needs a heavy run with leg parts. (prov is assigned below,
    # so this reads the manifest directly.)
    assert "leg consolidation (audit)" not in manifest.get(
        "provenance", {}), manifest
    # Loop cycle 394: the late leg-consolidation decision record.
    # Same guard pattern -- the fixture forms no leg parts, so the
    # late consolidation never evaluates a leg and the record must
    # be absent. A positive end-to-end check needs a heavy run
    # with leg parts.
    assert "leg consolidation (late records)" not in manifest.get(
        "provenance", {}), manifest
    # Loop cycle 396: the final debris-sweep decision record. The
    # fixture DOES reach the final sweep (it runs on every split),
    # so unlike the leg records above the record must be PRESENT --
    # one entry per swept mask in both stores. Every entry closes
    # arithmetic (input == kept + dropped) and the dropped px
    # equal the sum of the dropped components; a heavy run with leg
    # parts checks the completed leg-r entry for the drop.
    assert "debris sweep (final)" in manifest.get(
        "provenance", {}), manifest
    _sweep = json.loads(manifest["provenance"]["debris sweep (final)"])
    assert _sweep, _sweep
    for _rec in _sweep:
        assert _rec["input_px"] == \
            _rec["kept_px"] + _rec["dropped_px"], _rec
        assert _rec["dropped_px"] == sum(
            c["px"] for c in _rec["dropped_components"]), _rec
        assert _rec["store"] in ("parts", "completed"), _rec
        assert _rec["sweep"] in ("generic", "footwear"), _rec
    assert {r["store"] for r in _sweep} == \
        {"parts", "completed"}, _sweep
    # Loop cycle 397: the pre-claim debris-sweep decision record
    # -- the last unrecorded debris-sweep site (cycles 393-396
    # covered the (d) audit, the late leg consolidation, the
    # part-2 carve and the final sweep). The fixture reaches the
    # pre-claim sweep on every split, so the record must be
    # PRESENT -- one entry per swept part, store always "parts".
    # The fixture forms no footwear parts, so every entry here is
    # generic and carries no re-home keys (those exist only on
    # footwear entries, whose swept pixels are re-homed, not
    # deleted). A heavy run with footwear parts checks the
    # re-home destinations + unclaimed remainder.
    assert "debris sweep (pre-claim)" in manifest.get(
        "provenance", {}), manifest
    _presweep = json.loads(
        manifest["provenance"]["debris sweep (pre-claim)"])
    assert _presweep, _presweep
    for _rec in _presweep:
        assert _rec["input_px"] == \
            _rec["kept_px"] + _rec["dropped_px"], _rec
        assert _rec["dropped_px"] == sum(
            c["px"] for c in _rec["dropped_components"]), _rec
        assert _rec["store"] == "parts", _rec
        assert _rec["sweep"] in ("generic", "footwear"), _rec
        assert "rehome_destinations" not in _rec, _rec
        assert "rehome_unclaimed_px" not in _rec, _rec
    assert {r["sweep"] for r in _presweep} == {"generic"}, _presweep
    # Loop cycle 352: the late face-hair carve's live inputs -- the
    # pre-cut front hair mask the vote's hair proto pools from, and
    # the unmerged family protos + the per-store vote report in the
    # manifest provenance. The fixture reaches the carve in both
    # stores (provenance line: parts +2624 px, completed +365 px),
    # so the report's vote sizes must match those moves exactly.
    precut = os.path.join(out, "_dump_front_precut.png")
    assert os.path.isfile(precut), precut
    assert np.asarray(Image.open(precut)).shape == (h, w), precut
    assert np.asarray(Image.open(precut)).any(), precut
    prov = manifest.get("provenance", {})
    assert "face hair carve (late)" in prov, prov
    protos = json.loads(prov["face hair carve protos"])
    assert "hair" in protos and "skin" in protos, protos
    assert len(protos["hair"]) == 3, protos
    vote = json.loads(prov["face hair carve vote"])
    assert vote["parts"]["outcome"] == "moved", vote
    assert vote["completed"]["outcome"] == "moved", vote
    assert vote["parts"]["vote_px"] == 2624, vote
    assert vote["completed"]["vote_px"] == 365, vote
    assert vote["parts"]["emitted"] is False, vote
    assert vote["completed"]["emitted"] is True, vote
    # Loop cycle 354: the arm-zone rescue's live inputs -- the
    # claim-time hair-guard mask the lock guard judged against, and
    # the per-candidate record (lock cover + model agreement +
    # outcome). The fixture reaches the rescue (provenance line:
    # 2 zones confirmed by model vote), so the record must be live,
    # not vacuous: 10 closed regions formed, 2 candidates, both
    # confirmed by the model vote with 0.0 lock cover.
    guard = os.path.join(out, "_dump_hair_guard.png")
    assert os.path.isfile(guard), guard
    guard_arr = np.asarray(Image.open(guard))
    assert guard_arr.shape == (h, w), guard
    assert int((guard_arr > 0).sum()) == 17573, guard_arr
    rec = json.loads(prov["arm zones candidates"])
    assert rec["n_regions"] == 10, rec
    assert rec["n_candidates"] == 2, rec
    assert rec["n_confirmed"] == 2, rec
    assert rec["n_locks"] == 0, rec
    assert [c["outcome"] for c in rec["candidates"]] == [
        "confirmed:model", "confirmed:model"], rec
    assert [c["lock_cover"] for c in rec["candidates"]] == [0.0, 0.0], rec
    assert [c["model_agreement"] for c in rec["candidates"]] == [
        0.8791, 0.8715], rec
    # Loop cycle 355: the structural completion's live inputs -- the
    # per-layer hole mask (full silhouette minus visible mask) and
    # the fill path each completed layer took. The fixture completes
    # back hair + topwear through _complete_layer: back hair's hole
    # (17,130 px) is 9.7x its visible mask (1,768 px), so the
    # oversized-hole guard fires and the whole hole is painted the
    # flat hair-proto colour [241, 150, 180]; topwear's smaller hole
    # (2,344 px) takes the LaMa path with no flat colour at all.
    # The record is live, not vacuous: both paths are exercised and
    # each hole file's pixel count matches the record exactly.
    holes = sorted(f for f in os.listdir(out)
                   if f.startswith("_dump_completion_hole_"))
    assert holes == ["_dump_completion_hole_back hair.png",
                     "_dump_completion_hole_topwear.png"], holes
    for f in holes:
        arr = np.asarray(Image.open(os.path.join(out, f)))
        assert arr.shape == (h, w), f
    assert int((np.asarray(Image.open(os.path.join(
        out, "_dump_completion_hole_back hair.png"))) > 0).sum()) == 17130
    assert int((np.asarray(Image.open(os.path.join(
        out, "_dump_completion_hole_topwear.png"))) > 0).sum()) == 2344
    crec = json.loads(prov["completion holes"])
    assert sorted(crec) == ["arm-l", "arm-r", "back hair", "neck",
                            "topwear"], crec
    assert crec["back hair"] == {
        "vis_px": 1768, "hole_px": 17130, "path": "flat-primary",
        "flat_rgb": [241, 150, 180], "flat_px": 17130}, crec
    assert crec["topwear"] == {
        "vis_px": 27197, "hole_px": 2344, "path": "lama",
        "flat_rgb": None, "flat_px": 0}, crec
    # Loop cycle 358: the no-fill outcomes -- the fixture's neck +
    # both arms reach _complete_layer with a 0-px hole, so no fill
    # ran and no hole file is written (an all-black file is noise),
    # but the record now says so (path none:no-hole) instead of
    # leaving the layers absent, which previously also meant "never
    # went through _complete_layer". The holes list above is
    # unchanged: all three no-fill holes are 0 px. The record is
    # deterministic across identical runs (probe_cycle358_post.py).
    assert crec["neck"] == {
        "vis_px": 73, "hole_px": 0, "path": "none:no-hole",
        "flat_rgb": None, "flat_px": 0}, crec
    assert crec["arm-l"] == {
        "vis_px": 3421, "hole_px": 0, "path": "none:no-hole",
        "flat_rgb": None, "flat_px": 0}, crec
    assert crec["arm-r"] == {
        "vis_px": 3628, "hole_px": 0, "path": "none:no-hole",
        "flat_rgb": None, "flat_px": 0}, crec
    # Loop cycle 356: the hair-base underlay's live inputs -- the
    # hair_all mask (front union back hair at build time, eye band
    # removed) the flat-proto fill judged against, and the
    # painted/kept split of the base mask. The fixture builds a hair
    # base: 16,581 base px, of which 2,540 sit outside hair_all and
    # were painted the flat hair-proto colour [241, 150, 180] (the
    # same proto the back-hair completion used, cycle 355), and
    # 14,041 kept source colour. The dump file's pixel count matches
    # the record's hair_all_px exactly, and the record is
    # deterministic across identical runs (probe_cycle356_post.py).
    hall = os.path.join(out, "_dump_hair_all.png")
    assert os.path.isfile(hall), hall
    hall_arr = np.asarray(Image.open(hall))
    assert hall_arr.shape == (h, w), hall_arr
    assert int((hall_arr > 0).sum()) == 17573, hall_arr
    urec = json.loads(prov["hair base underlay"])
    assert urec == {
        "hair_all_px": 17573, "base_mask_px": 16581, "flat_px": 2540,
        "kept_px": 14041, "flat_rgb": [241, 150, 180],
        "blur_sigma": 2.5, "scale": 0.94}, urec
    # Loop cycle 357: the face cleaning's live inputs -- the face_full
    # extent the cleaning judged against and the face_hole mask Telea
    # inpainted, plus whether the iris-residue rebuild / flat skin
    # fill fired. The fixture cleans a face: 23,805 extent px, of
    # which 7,354 (30.9%) are hole -- Telea-painted -- and 16,451
    # kept source colour; no rebuild fired (no iris-coloured residue
    # outside the first hole) and no flat fill ran (it only runs
    # inside the rebuild branch). The dump files' pixel counts match
    # the record exactly, and the record is deterministic across
    # identical runs (probe_cycle357_post.py). NOTE: the cleaning-time
    # face_full (23,805) is 398 px below the pre-carve face mask
    # (24,203) -- later steps modify the completed face mask after
    # cleaning, so the record pins the cleaning-time extent, not the
    # pre-carve one.
    ffull = os.path.join(out, "_dump_face_full.png")
    assert os.path.isfile(ffull), ffull
    ffull_arr = np.asarray(Image.open(ffull))
    assert ffull_arr.shape == (h, w), ffull
    assert int((ffull_arr > 0).sum()) == 23805, ffull
    fhole = os.path.join(out, "_dump_face_hole.png")
    assert os.path.isfile(fhole), fhole
    fhole_arr = np.asarray(Image.open(fhole))
    assert fhole_arr.shape == (h, w), fhole
    assert int((fhole_arr > 0).sum()) == 7354, fhole
    frec = json.loads(prov["face cleaning holes"])
    assert frec == {
        "face_full_px": 23805, "face_hole_px": 7354, "vis_px": 16451,
        "rebuilt": False, "resid_px": 0, "flat_fill_px": 0,
        "flat_rgb": None}, frec
    # Loop cycle 359: the claim-time regions -- one entry per
    # line-bounded region with its in_face fraction, the colour-rule
    # verdicts (before / after the model override), the model vote,
    # and the part it was claimed into. The fixture claims 11
    # regions; the record is live, not vacuous: the face region
    # (17,268 px, in_face 0.9298) passes the 0.55 line, the big
    # topwear region (22,369 px, model class 3 at 0.9609) sits wholly
    # outside the face box, and one small region (id 7) shows the
    # model override live -- the colour rules call it skin, the
    # model votes class 3 at 0.9406, and the effective skin verdict
    # is False, so it lands in topwear. The main hair mass (17,573
    # px -- the same figure as the cycle-354 hair-guard mask) is
    # split by the front zone: 78.32% front hair, 21.68% back hair,
    # the shares summing to exactly 1.0 -- loop cycle 360 fixed the
    # old double-claim, where the front side took the zone dilated
    # by 2 while the back side took ~zone, so the 142-px dilation
    # band was claimed by both parts and the shares summed to
    # 1.0081. The record is deterministic across identical runs
    # (probe_cycle359_post.py).
    creg = json.loads(prov["claim regions"])
    assert creg["face_box"] == [167, 125, 314, 296], creg
    assert creg["in_face_threshold"] == 0.55, creg
    assert creg["n_regions"] == 11, creg
    regs = creg["regions"]
    assert len(regs) == 11, regs
    assert [r["id"] for r in regs] == list(range(11)), regs
    for r in regs:
        _keys = [
            "area", "bbox", "central_below", "centroid", "claim",
            "hair_eff", "hair_possible", "hair_rule", "id", "in_face",
            "model", "skin_eff", "skin_rule"]
        if "claim_parts" in r:
            _keys = sorted(_keys + ["claim_parts"])
        assert sorted(r) == _keys, r
        assert r["area"] >= 24, r
        assert 0.0 <= r["in_face"] <= 1.0, r
    from collections import Counter as _Counter
    assert dict(_Counter(r["claim"] for r in regs)) == {
        "back hair + front hair": 1, "headwear": 1, "face": 1,
        "in-face (pixel-wise)": 3, "neck": 1, "topwear": 2,
        "arm-l": 1, "arm-r": 1}, regs
    face_r = [r for r in regs if r["claim"] == "face"]
    assert len(face_r) == 1, regs
    assert face_r[0] == {
        "id": 2, "area": 17268, "bbox": [168, 133, 313, 312],
        "centroid": [240.0, 219.9], "in_face": 0.9298,
        "skin_rule": True, "hair_rule": False, "skin_eff": True,
        "hair_eff": False, "hair_possible": False,
        "central_below": False, "model": [6, 0.8277],
        "claim": "face"}, face_r
    split_r = [r for r in regs if "claim_parts" in r]
    assert len(split_r) == 1, regs
    assert split_r[0] == {
        "id": 0, "area": 17573, "bbox": [119, 44, 362, 324],
        "centroid": [240.0, 201.8], "in_face": 0.1106,
        "skin_rule": False, "hair_rule": True, "skin_eff": False,
        "hair_eff": True, "hair_possible": True,
        "central_below": False, "model": [1, 0.5269],
        "claim": "back hair + front hair",
        "claim_parts": {"front hair": 0.7832,
                        "back hair": 0.2168}}, split_r
    over_r = [r for r in regs if r["id"] == 7]
    assert over_r[0] == {
        "id": 7, "area": 1060, "bbox": [218, 319, 263, 346],
        "centroid": [240.0, 333.7], "in_face": 0.0,
        "skin_rule": True, "hair_rule": False, "skin_eff": False,
        "hair_eff": False, "hair_possible": True,
        "central_below": True, "model": [3, 0.9406],
        "claim": "topwear"}, over_r
    # Loop cycle 361: the live colour-family groups the emit audit
    # judged by -- the merged groups (families within 12 Lab are
    # one group), not the single-family protos. The fixture's audit
    # groups are three single-member groups; the hair proto
    # [184, 166, 127] matches the "hair proto" record and the skin
    # proto [237, 133, 143] the "skin proto" record, so the record
    # is consistent with the protos the split already published.
    # No merge is exercised here (leg/footwear never form parts on
    # this fixture) -- the merged-group branch is exercised by the
    # sheet views below, where hair + topwear merge into one group.
    # The record is deterministic across identical runs
    # (probe_cycle361_post.py).
    grec = json.loads(prov["colour family groups"])
    assert grec == {
        "merge_dist": 12.0,
        "groups": [
            {"label": "hair", "proto": [184.0, 166.0, 127.0],
             "members": ["hair"]},
            {"label": "skin", "proto": [237.0, 133.0, 143.0],
             "members": ["skin"]},
            {"label": "topwear", "proto": [246.0, 128.0, 128.0],
             "members": ["topwear"]}]}, grec
    # Loop cycle 362: the piece-split decisions -- per _piece_split
    # call, the candidates, the naming rule's inputs, and the purity
    # verdicts. The fixture's topwear call is the live purity-skip
    # branch: the dress fragments into 2 components and the 788-px
    # one is purity-dropped (0% topwear, dominant hair), so only 1
    # is kept and no split happens -- the exact way skirts disappear
    # (cycle 334). The back-hair call is the live split branch: 3
    # components named piece 01/02/03 (non-semantic base, so branch
    # is null and centroid_in_face_box is null for all three). The
    # record is deterministic across identical runs
    # (probe_cycle362_sheet.py).
    drec = json.loads(prov["piece split decisions"])
    assert drec == {
        "calls": [
            {"base": "topwear", "semantic": True,
             "outcome": "skipped:purity", "vis_px": 25723,
             "n_components": 2, "n_kept": 1,
             "dropped": [{"px": 788, "share": 0.0,
                          "dominant": "hair"}],
             "n_after_separation": None, "hem_y": None,
             "garment_bbox": None, "garment_width": None,
             "fcx": None, "fw": None, "components": []},
            {"base": "back hair", "semantic": False,
             "outcome": "split", "vis_px": 14004,
             "n_components": 3, "n_kept": 3, "dropped": [],
             "n_after_separation": 3, "hem_y": 129,
             "garment_bbox": [128, 51, 350, 323],
             "garment_width": 222, "fcx": 240.5, "fw": 147,
             "components": [
                 {"name": "back hair piece 01", "branch": None,
                  "px": 9545, "bbox": [152, 52, 329, 129],
                  "centroid": [240.2, 95.4], "bottom": 129,
                  "hem_minus_4": 125, "width": 177,
                  "width_line": 122.1, "is_biggest": True,
                  "centroid_in_face_box": None},
                 {"name": "back hair piece 02", "branch": None,
                  "px": 1713, "bbox": [137, 253, 215, 318],
                  "centroid": [170.0, 287.5], "bottom": 318,
                  "hem_minus_4": 125, "width": 78,
                  "width_line": 122.1, "is_biggest": False,
                  "centroid_in_face_box": None},
                 {"name": "back hair piece 03", "branch": None,
                  "px": 1374, "bbox": [266, 264, 344, 323],
                  "centroid": [307.9, 291.2], "bottom": 323,
                  "hem_minus_4": 125, "width": 78,
                  "width_line": 122.1, "is_biggest": False,
                  "centroid_in_face_box": None}]}]}, drec
    # Loop cycle 363: the feature cutouts' claim-time state -- per
    # feature mask, the pixels already claimed by another part when
    # the cutout was added, and by which parts -- plus whether any
    # face skin region was classified (the trigger behind the "No
    # face skin region classified" warning, the (27) discriminator
    # candidate). The fixture classifies face skin, and every
    # feature's claimed pixels sit in the face part only: the blushes
    # are wholly inside it (476/476 px each), the eyebrows mostly
    # (269/308, 229/308), the nose barely (7/118 -- 111 px were
    # never claimed by any part at feature time). No feature pixel
    # is claimed by a hair part here -- the masks are cut with a
    # ~hair_all exclusion -- so the record is live, not vacuous:
    # claimed_by distinguishes the face-owned features from the
    # never-claimed nose pixels. The record is deterministic across
    # identical runs (probe_cycle363_post.py).
    fcut = json.loads(prov["feature cutouts"])
    assert fcut == {
        "face_skin_classified": True,
        "features": {
            "eyewhite-l": {"px": 697, "claimed_px": 243,
                           "unclaimed_px": 454,
                           "claimed_by": {"face": 243}},
            "eyelash-l": {"px": 490, "claimed_px": 127,
                          "unclaimed_px": 363,
                          "claimed_by": {"face": 127}},
            "eyewhite-r": {"px": 729, "claimed_px": 207,
                           "unclaimed_px": 522,
                           "claimed_by": {"face": 207}},
            "eyelash-r": {"px": 526, "claimed_px": 108,
                          "unclaimed_px": 418,
                          "claimed_by": {"face": 108}},
            "eyebrow-l": {"px": 308, "claimed_px": 269,
                          "unclaimed_px": 39,
                          "claimed_by": {"face": 269}},
            "eyebrow-r": {"px": 308, "claimed_px": 229,
                          "unclaimed_px": 79,
                          "claimed_by": {"face": 229}},
            "nose": {"px": 118, "claimed_px": 7, "unclaimed_px": 111,
                     "claimed_by": {"face": 7}},
            "mouth": {"px": 225, "claimed_px": 139,
                      "unclaimed_px": 86,
                      "claimed_by": {"face": 139}},
            "blush-l": {"px": 476, "claimed_px": 476,
                        "unclaimed_px": 0,
                        "claimed_by": {"face": 476}},
            "blush-r": {"px": 476, "claimed_px": 476,
                        "unclaimed_px": 0,
                        "claimed_by": {"face": 476}}}}, fcut
    # Loop cycle 364: the strand cut's decisions + the purity
    # verdicts -- the (2) hair-purity question at emit time. The
    # fixture's line cut finds only 1 separable piece, so the
    # vertical-bands fallback fires (6 bands, none merged, no
    # Gate-4 repair); all 6 strands pass the 85% line at
    # hair_share 1.0, so no strand is dropped or salvaged -- the
    # kept branch is exercised here, the dropped/salvaged branches
    # need a heavy run (a leg-strand on a real split). The verdict
    # px are cut-time sizes: the leftover claim grows the final
    # strand layers bigger afterwards (strand 01 is 5,254 px here
    # but 6,301 px as a final layer). The record is deterministic
    # across identical runs (probe_cycle364_post.py).
    srec = json.loads(prov["hair strands detail"])
    assert srec == {
        "cut": {
            "ran": True, "fallback_bands": True, "n_raw": 1,
            "n_refined": 6, "n_after_merge": 6, "n_cut": 6,
            "repair_fired": False, "kept_as_one": False,
            "n_final": 6},
        "purity": {
            "ran": True, "min_share": 0.85,
            "verdicts": [
                {"name": "hair strand 01", "px": 5254,
                 "hair_share": 1.0, "outcome": "kept",
                 "carved_px": 0, "core_share": None,
                 "px_after": 5254},
                {"name": "hair strand 02", "px": 1507,
                 "hair_share": 1.0, "outcome": "kept",
                 "carved_px": 0, "core_share": None,
                 "px_after": 1507},
                {"name": "hair strand 03", "px": 123,
                 "hair_share": 1.0, "outcome": "kept",
                 "carved_px": 0, "core_share": None,
                 "px_after": 123},
                {"name": "hair strand 04", "px": 120,
                 "hair_share": 1.0, "outcome": "kept",
                 "carved_px": 0, "core_share": None,
                 "px_after": 120},
                {"name": "hair strand 05", "px": 1641,
                 "hair_share": 1.0, "outcome": "kept",
                 "carved_px": 0, "core_share": None,
                 "px_after": 1641},
                {"name": "hair strand 06", "px": 5118,
                 "hair_share": 1.0, "outcome": "kept",
                 "carved_px": 0, "core_share": None,
                 "px_after": 5118}]}}, srec
    # Loop cycle 365: the footwear rescue's per-condition evaluation
    # + rebuild inputs. The fixture forms no leg parts (cycle 292),
    # so both sides take the skip branch -- the record is present
    # and uniform, but the kept-valid / rescued / dropped branches
    # are exercised only by the unit test in test_split.py (the
    # cycle-352 precedent: the dump fixture cannot reach the site
    # with legs). A heavy run with SAM + a model must confirm the
    # live branches record.
    fwrec = json.loads(prov["footwear rescue"])
    _skip = {"leg_px": 0, "leg_bbox": None, "leg_h": None,
             "prior_px": None, "prior_bbox": None,
             "prior_biggest_px": None, "conditions": None,
             "valid": False, "rebuild": None,
             "outcome": "skipped:no-leg", "swept": False}
    assert fwrec == {"l": _skip, "r": _skip}, fwrec
    # Loop cycle 370: the underlap ring's live inputs -- per emitted
    # cutout, the ring px, its written median colour + family vote,
    # and the part median + vote the inpaint was biased from. Cycle
    # 368 named ring membership as the missing measurement behind
    # (30): the back sleeve-r hair comps are repainted by the ring
    # (identified by elimination), but which pixels the ring covers
    # and why its fill votes hair while the sleeve median votes leg
    # is unreconstructed. The fixture reproduces the family mismatch
    # live: arm-l's ring median [181,156,139] votes hair while its
    # part median [255,230,205] votes skin -- the inpaint fill is
    # NOT the part's own colour on arm-l. (Before cycle 440 arm-r's
    # ring median [170,145,129] voted no family at all; the (k1)
    # fix keeps the arm-r column, so its ring now votes skin like
    # its part median -- see the cycle-440 note below.) The hair layers'
    # rings all vote hair, as their part medians do. Back hair /
    # topwear / neck / face never take underlap, and the thin
    # features (nose/mouth/eyebrow/eyelash) are excluded too, so
    # only these 12 cutouts appear. The ring medians are the
    # post-fringe written colours (fringe_px counts the ring pixels
    # the fringe repaint overwrote). The record is deterministic
    # across identical runs (probe_cycle370_rings.py, re-run).
    # Loop cycle 440: arm-r's ring median now votes skin, and
    # Hair strand 05's ring/fringe each lose 5 px -- the (k1) fix
    # keeps the (g)-exempt arm-r column component (751 px pale
    # skin, bbox x293-314 y201-256) that the (k) used to drop as
    # a far stray, so arm-r grows 3,027 -> 3,783 true px, its
    # ring extends up to y199 and covers the kept skin, and the
    # 5 px the kept piece now occupies leave strand 05's ring.
    # Verified by direct mask diff (probe_cycle440_fixture.py):
    # new-minus-old is exactly that one 756-px component, 751
    # of its px pale-warm, old-minus-new is empty.
    urec = json.loads(prov["underlap rings"])
    assert urec["underlap_px"] == 6, urec
    assert [l["name"] for l in urec["layers"]] == [
        "back hair piece 01", "back hair piece 02",
        "back hair piece 03", "arm-l", "arm-r", "front hair",
        "hair strand 01", "hair strand 02", "hair strand 03",
        "hair strand 04", "hair strand 05", "hair strand 06"], urec
    _hair = [240, 150, 180]
    _skin = [255, 230, 205]
    assert urec["layers"] == [
        {"name": "back hair piece 01", "kind": "cutout",
         "true_px": 9545, "ring_px": 2337,
         "ring_bbox": [148, 49, 332, 133],
         "ring_median_rgb": _hair, "ring_family": "hair",
         "part_median_rgb": _hair, "part_median_family": "hair",
         "fringe_px": 395},
        {"name": "back hair piece 02", "kind": "cutout",
         "true_px": 1622, "ring_px": 159,
         "ring_bbox": [133, 260, 218, 322],
         "ring_median_rgb": _hair, "ring_family": "hair",
         "part_median_rgb": _hair, "part_median_family": "hair",
         "fringe_px": 80},
        {"name": "back hair piece 03", "kind": "cutout",
         "true_px": 1357, "ring_px": 178,
         "ring_bbox": [261, 260, 348, 327],
         "ring_median_rgb": _hair, "ring_family": "hair",
         "part_median_rgb": _hair, "part_median_family": "hair",
         "fringe_px": 94},
        {"name": "arm-l", "kind": "cutout",
         "true_px": 2997, "ring_px": 300,
         "ring_bbox": [133, 330, 165, 458],
         "ring_median_rgb": [181, 156, 139], "ring_family": "hair",
         "part_median_rgb": _skin, "part_median_family": "skin",
         "fringe_px": 120},
        {"name": "arm-r", "kind": "cutout",
         "true_px": 3783, "ring_px": 291,
         "ring_bbox": [308, 199, 347, 461],
         "ring_median_rgb": _skin, "ring_family": "skin",
         "part_median_rgb": _skin, "part_median_family": "skin",
         "fringe_px": 146},
        {"name": "front hair", "kind": "cutout",
         "true_px": 2677, "ring_px": 658,
         "ring_bbox": [139, 123, 332, 328],
         "ring_median_rgb": _hair, "ring_family": "hair",
         "part_median_rgb": _hair, "part_median_family": "hair",
         "fringe_px": 362},
        {"name": "hair strand 01", "kind": "cutout",
         "true_px": 6074, "ring_px": 328,
         "ring_bbox": [118, 72, 168, 264],
         "ring_median_rgb": _hair, "ring_family": "hair",
         "part_median_rgb": _hair, "part_median_family": "hair",
         "fringe_px": 163},
        {"name": "hair strand 02", "kind": "cutout",
         "true_px": 1445, "ring_px": 274,
         "ring_bbox": [154, 126, 197, 264],
         "ring_median_rgb": _hair, "ring_family": "hair",
         "part_median_rgb": _hair, "part_median_family": "hair",
         "fringe_px": 137},
        {"name": "hair strand 03", "kind": "cutout",
         "true_px": 372, "ring_px": 155,
         "ring_bbox": [196, 43, 248, 61],
         "ring_median_rgb": [189, 119, 138], "ring_family": "hair",
         "part_median_rgb": _hair, "part_median_family": "hair",
         "fringe_px": 56},
        {"name": "hair strand 04", "kind": "cutout",
         "true_px": 368, "ring_px": 154,
         "ring_bbox": [236, 43, 289, 62],
         "ring_median_rgb": [190, 119, 139], "ring_family": "hair",
         "part_median_rgb": _hair, "part_median_family": "hair",
         "fringe_px": 57},
        {"name": "hair strand 05", "kind": "cutout",
         "true_px": 1617, "ring_px": 264,
         "ring_bbox": [281, 127, 328, 263],
         "ring_median_rgb": _hair, "ring_family": "hair",
         "part_median_rgb": _hair, "part_median_family": "hair",
         "fringe_px": 175},
        {"name": "hair strand 06", "kind": "cutout",
         "true_px": 5925, "ring_px": 257,
         "ring_bbox": [316, 76, 363, 264],
         "ring_median_rgb": _hair, "ring_family": "hair",
         "part_median_rgb": _hair, "part_median_family": "hair",
         "fringe_px": 98}], urec


def test_split_writes_no_dumps_by_default():
    tmp = tempfile.mkdtemp(prefix="amvcharsplit_dump_off_")
    out = os.path.join(tmp, "result")
    manifest = _run_split(out, False)
    assert not os.path.exists(os.path.join(out, "_dump_fg.png"))
    assert not os.path.exists(os.path.join(out, "_dump_fg_alpha.png"))
    assert not os.path.exists(os.path.join(out, "_dump_preclaim"))
    assert not os.path.exists(os.path.join(out, "_dump_presanity"))
    assert not os.path.exists(os.path.join(out, "_dump_precarve"))
    # Loop cycle 352: the late-carve inputs stay undumped too --
    # no pre-cut mask file, and no carve protos / vote report in
    # the manifest provenance.
    assert not os.path.exists(
        os.path.join(out, "_dump_front_precut.png"))
    prov = manifest.get("provenance", {})
    assert "face hair carve protos" not in prov, prov
    assert "face hair carve vote" not in prov, prov
    # Loop cycle 354: no hair-guard mask file, and no arm-zone
    # candidate record in the manifest provenance.
    assert not os.path.exists(os.path.join(out, "_dump_hair_guard.png"))
    assert "arm zones candidates" not in prov, prov
    # Loop cycle 355: no completion-hole masks, and no completion
    # record in the manifest provenance.
    assert not [f for f in os.listdir(out)
                if f.startswith("_dump_completion_hole_")], out
    assert "completion holes" not in prov, prov
    # Loop cycle 356: no hair_all mask, and no hair-base underlay
    # record in the manifest provenance.
    assert not os.path.exists(os.path.join(out, "_dump_hair_all.png"))
    assert "hair base underlay" not in prov, prov
    # Loop cycle 357: no face_full / face_hole masks, and no
    # face-cleaning record in the manifest provenance.
    assert not os.path.exists(os.path.join(out, "_dump_face_full.png"))
    assert not os.path.exists(os.path.join(out, "_dump_face_hole.png"))
    assert "face cleaning holes" not in prov, prov
    # Loop cycle 359: no claim-regions record in the manifest
    # provenance (the per-region verdict flags are still stashed on
    # the region dicts, but the record is built and emitted only
    # under --dump-intermediates).
    assert "claim regions" not in prov, prov
    # Loop cycle 361: no colour-family-groups record in the
    # manifest provenance.
    assert "colour family groups" not in prov, prov
    # Loop cycle 362: no piece-split-decisions record in the
    # manifest provenance.
    assert "piece split decisions" not in prov, prov
    # Loop cycle 363: no feature-cutouts record in the manifest
    # provenance.
    assert "feature cutouts" not in prov, prov
    # Loop cycle 364: no hair-strands-detail record in the manifest
    # provenance.
    assert "hair strands detail" not in prov, prov
    # Loop cycle 365: no footwear-rescue record in the manifest
    # provenance.
    assert "footwear rescue" not in prov, prov
    # Loop cycle 370: no underlap-rings record in the manifest
    # provenance.
    assert "underlap rings" not in prov, prov
    # Loop cycle 393: no leg-consolidation (audit) record in the
    # manifest provenance.
    assert "leg consolidation (audit)" not in prov, prov
    # Loop cycle 394: no leg-consolidation (late) record in the
    # manifest provenance.
    assert "leg consolidation (late records)" not in prov, prov
    # Loop cycle 396: no final debris-sweep record in the manifest
    # provenance.
    assert "debris sweep (final)" not in prov, prov
    # Loop cycle 397: no pre-claim debris-sweep record in the
    # manifest provenance.
    assert "debris sweep (pre-claim)" not in prov, prov


class _FakeBiRefNet:
    """Sheet band detection only: fg = any channel below near-white.

    The real BiRefNet load is a heavy-window job; the fake stands in
    for band finding (dress 245 < 250; pure-white canvas is
    background). split_sheet imports BiRefNetOnnx from .backends at
    call time, so patching the module attribute reaches it.
    """

    def __init__(self, quality=False):
        pass

    def alpha(self, img01):
        fg = (img01 < 250.0 / 255.0).any(axis=2)
        return fg.astype(np.float32)


def _build_sheet(path, char_px=120, gap=20, n_bands=2):
    """n-band sheet from downscaled synthetic characters.

    split_sheet upscales each crop to ~1400 px tall (scale capped at
    8), so a 480-px figure costs ~141 s per view in-process (loop
    cycle 127 timing). A 120-px figure upscales 8x to 960 px per
    view -- same wiring, a fraction of the time. Regions survive
    the downscale as blobs; the split only needs to complete.
    """
    tmp = tempfile.mkdtemp(prefix="amvcharsplit_dump_sheet_")
    char = test_split._draw_character(os.path.join(tmp, "char.png"))
    rgba = Image.open(char).convert("RGBA").resize(
        (char_px, char_px), Image.LANCZOS)
    W, H = n_bands * char_px + (n_bands - 1) * gap, char_px
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    for i in range(n_bands):
        sheet.paste(rgba, (i * (char_px + gap), 0), rgba)
    sheet.save(path)
    return path


def test_sheet_writes_intermediate_dumps_per_view():
    from amvcharsplit import backends
    tmp = tempfile.mkdtemp(prefix="amvcharsplit_dump_sheet_on_")
    src = _build_sheet(os.path.join(tmp, "sheet.png"))
    out = os.path.join(tmp, "result")
    real = backends.BiRefNetOnnx
    backends.BiRefNetOnnx = _FakeBiRefNet
    try:
        manifest = partsplit.split_sheet(
            src, out, remove_bg=False, cut_hair=True, complete_hidden=True,
            detect_face=False, use_sam=False, dump_intermediates=True)
    finally:
        backends.BiRefNetOnnx = real
    assert len(manifest["layers"]) > 0, manifest
    # Per-view dirs are renamed from view_<n> to their labels
    # (front/side/back) after labelling.
    views_root = os.path.join(out, "views")
    views = sorted(d for d in os.listdir(views_root)
                   if os.path.isdir(os.path.join(views_root, d)))
    assert len(views) == 2, views
    for v in views:
        vdir = os.path.join(views_root, v)
        for name in ("_dump_fg.png", "_dump_fg_alpha.png"):
            assert os.path.isfile(os.path.join(vdir, name)), vdir
        pre = os.path.join(vdir, "_dump_preclaim")
        dumped = sorted(f for f in os.listdir(pre) if f.endswith(".png"))
        assert dumped and "face.png" in dumped, dumped
        # Loop cycle 300: pre-sanity dump per view, same parts as
        # the pre-claim dump.
        psan = os.path.join(vdir, "_dump_presanity")
        dumped_psan = sorted(f for f in os.listdir(psan)
                             if f.endswith(".png"))
        assert dumped_psan == dumped, (dumped_psan, dumped)
        # Loop cycle 303: pre-carve dump per view -- completed
        # masks + cutters, every file the view's canvas shape
        # (read off its own _dump_fg.png, which the loop above
        # already asserted exists).
        pcar = os.path.join(vdir, "_dump_precarve")
        assert os.path.isdir(pcar), pcar
        dumped_pcar = sorted(f for f in os.listdir(pcar)
                             if f.endswith(".png"))
        fg_shape = np.asarray(Image.open(
            os.path.join(vdir, "_dump_fg.png"))).shape
        for f in dumped_pcar:
            assert np.asarray(
                Image.open(os.path.join(pcar, f))).shape == fg_shape
        # Loop cycle 352: the late-carve inputs land per view too.
        # Each view is the same character, so the carve fires and
        # the vote report + pre-cut mask must be present in it.
        vman = json.load(open(os.path.join(vdir, "manifest.json")))
        vprov = vman.get("provenance", {})
        assert "face hair carve (late)" in vprov, vprov
        assert "face hair carve vote" in vprov, vprov
        vote = json.loads(vprov["face hair carve vote"])
        assert vote["parts"]["outcome"] == "moved", vote
        assert vote["completed"]["outcome"] == "moved", vote
        assert os.path.isfile(
            os.path.join(vdir, "_dump_front_precut.png")), vdir
        # Loop cycle 354: the arm-zone record lands per view too.
        # Each view is the same character, so the rescue fires and
        # the guard mask + candidate record must be present in it.
        # The upscaled sheet views form one extra right-side
        # candidate vs the single-view fixture (3 candidates, the
        # extra one refused on the model vote at 0.0544 agreement),
        # while the same 2 zones confirm -- the record captures
        # that per-view difference instead of hiding it.
        assert os.path.isfile(
            os.path.join(vdir, "_dump_hair_guard.png")), vdir
        rec = json.loads(vprov["arm zones candidates"])
        assert rec["n_candidates"] == 3, rec
        assert rec["n_confirmed"] == 2, rec
        assert rec["n_locks"] == 0, rec
        assert [c["outcome"] for c in rec["candidates"]] == [
            "refused:model-vote", "confirmed:model",
            "confirmed:model"], rec
        # Loop cycle 355: the completion record lands per view too.
        # The upscaled sheet views complete only topwear through
        # _complete_layer (back hair stays a cutout in both views,
        # so it records nothing -- only layers that actually complete
        # appear): one hole file, one record entry, identical in
        # both views.
        # Loop cycle 358: the no-fill outcomes land per view too.
        # Both arms reach _complete_layer in the sheet views: arm-l
        # has a 1-px hole (path none:hole<30, with a 1-px hole file)
        # and arm-r a 0-px hole (none:no-hole, no file). Neck never
        # reaches _complete_layer here -- it is not in the views'
        # parts at all -- so it stays absent from the record, which
        # is now exactly the distinction the record makes: absent
        # means "never ran", a none-path entry means "ran, no fill".
        vholes = sorted(f for f in os.listdir(vdir)
                        if f.startswith("_dump_completion_hole_"))
        assert vholes == ["_dump_completion_hole_arm-l.png",
                          "_dump_completion_hole_topwear.png"], vholes
        assert int((np.asarray(Image.open(os.path.join(
            vdir, "_dump_completion_hole_arm-l.png"))) > 0).sum()) == 1
        assert int((np.asarray(Image.open(os.path.join(
            vdir, "_dump_completion_hole_topwear.png"))) > 0).sum()) \
            == 25649
        vcrec = json.loads(vprov["completion holes"])
        assert vcrec == {
            "topwear": {
                "vis_px": 205442, "hole_px": 25649, "path": "lama",
                "flat_rgb": None, "flat_px": 0},
            "arm-l": {
                "vis_px": 15383, "hole_px": 1, "path": "none:hole<30",
                "flat_rgb": None, "flat_px": 0},
            "arm-r": {
                "vis_px": 7953, "hole_px": 0, "path": "none:no-hole",
                "flat_rgb": None, "flat_px": 0}}, vcrec
        # Loop cycle 356: the hair-base underlay record lands per view
        # too. The upscaled sheet views take the no-proto branch
        # (hair_proto None, so no flat fill ran): flat_rgb null,
        # flat_px 0, kept_px == base_mask_px -- the null branch is
        # exercised here, not just the flat branch in the single view.
        # Both views are the same character, so the record is
        # identical in both; the dump file's pixel count matches the
        # record's hair_all_px exactly.
        assert os.path.isfile(
            os.path.join(vdir, "_dump_hair_all.png")), vdir
        hall_arr = np.asarray(Image.open(
            os.path.join(vdir, "_dump_hair_all.png")))
        assert hall_arr.shape == fg_shape, vdir
        assert int((hall_arr > 0).sum()) == 31138, vdir
        urec = json.loads(vprov["hair base underlay"])
        assert urec == {
            "hair_all_px": 31138, "base_mask_px": 227, "flat_px": 0,
            "kept_px": 227, "flat_rgb": None,
            "blur_sigma": 2.5, "scale": 0.94}, urec
        # Loop cycle 357: the face-cleaning record lands per view
        # too. Both views are the same character, so the record is
        # identical in both: 94,298 extent px, 26,871 (28.5%) hole,
        # 67,427 kept source; no rebuild, no flat fill -- the same
        # no-rebuild branch as the single view. The dump files'
        # pixel counts match the record exactly.
        assert os.path.isfile(
            os.path.join(vdir, "_dump_face_full.png")), vdir
        assert os.path.isfile(
            os.path.join(vdir, "_dump_face_hole.png")), vdir
        vfull_arr = np.asarray(Image.open(
            os.path.join(vdir, "_dump_face_full.png")))
        assert vfull_arr.shape == fg_shape, vdir
        assert int((vfull_arr > 0).sum()) == 94298, vdir
        vhole_arr = np.asarray(Image.open(
            os.path.join(vdir, "_dump_face_hole.png")))
        assert vhole_arr.shape == fg_shape, vdir
        assert int((vhole_arr > 0).sum()) == 26871, vdir
        vfrec = json.loads(vprov["face cleaning holes"])
        assert vfrec == {
            "face_full_px": 94298, "face_hole_px": 26871,
            "vis_px": 67427, "rebuilt": False, "resid_px": 0,
            "flat_fill_px": 0, "flat_rgb": None}, vfrec
        # Loop cycle 359: the claim-regions record lands per view
        # too. The upscaled sheet views form a single line-bounded
        # region each (the upscale blurs the line art, so the body
        # is one component), claimed topwear -- no region passes the
        # 0.55 in_face line in either view, so no face region exists
        # at claim time there; the face part the views ship comes
        # from the trained-model structural masks, not the claim
        # loop. The record captures that per-view difference instead
        # of hiding it: both views carry the identical degenerate
        # record (same character, same face box).
        assert "claim regions" in vprov, vprov
        vcreg = json.loads(vprov["claim regions"])
        assert vcreg["face_box"] == [123, 199, 423, 550], vcreg
        assert vcreg["in_face_threshold"] == 0.55, vcreg
        assert vcreg["n_regions"] == 1, vcreg
        assert len(vcreg["regions"]) == 1, vcreg
        _vr = vcreg["regions"][0]
        assert _vr["claim"] == "topwear", _vr
        assert _vr["in_face"] < 0.55, _vr
        assert "claim_parts" not in _vr, _vr
        # Loop cycle 361: the colour-family-groups record lands per
        # view too. The upscaled sheet views DO exercise a merge the
        # single view never does: hair + topwear merge into one
        # group (proto [255, 128, 128] -- the pale topwear tone),
        # with the main hair tone [184, 166, 127] surviving as the
        # second-tone group and their midpoint [219.5, 147, 127.5]
        # as the third hair group. Both views are the same character,
        # so the record is identical in both; the merged label is the
        # members joined by "/" in sorted order.
        vgrec = json.loads(vprov["colour family groups"])
        assert vgrec == {
            "merge_dist": 12.0,
            "groups": [
                {"label": "hair/topwear",
                 "proto": [255.0, 128.0, 128.0],
                 "members": ["hair", "topwear"]},
                {"label": "skin", "proto": [232.0, 132.0, 142.0],
                 "members": ["skin"]},
                {"label": "hair", "proto": [184.0, 166.0, 127.0],
                 "members": ["hair"]},
                {"label": "hair", "proto": [219.5, 147.0, 127.5],
                 "members": ["hair"]}]}, vgrec
        # Loop cycle 362: the piece-split-decisions record lands per
        # view too. The upscaled sheet views DO split topwear (the
        # single view's dress stays one component and its topwear
        # call is purity-skipped): 6 candidates enter purity, 4 are
        # dropped -- one with no dominant group at all (the fallback
        # path, dominant null) -- and 2 are kept and named skirt +
        # bodice. The skirt passes the rule on both inputs (bottom
        # 912 >= hem 911 - 4, width 536 >= 55% of 536); the bodice
        # fails it on the bottom (894 < 907) and is named as the
        # biggest instead. Both views are the same character, so the
        # record is identical in both.
        vdrec = json.loads(vprov["piece split decisions"])
        assert vdrec == {
            "calls": [
                {"base": "topwear", "semantic": True,
                 "outcome": "split", "vis_px": 179738,
                 "n_components": 6, "n_kept": 2,
                 "dropped": [
                     {"px": 6719, "share": 0.0, "dominant": None},
                     {"px": 5238, "share": 0.0, "dominant": "hair"},
                     {"px": 3979, "share": 0.0, "dominant": "hair"},
                     {"px": 3877, "share": 0.2213,
                      "dominant": "hair/topwear"}],
                 "n_after_separation": 2, "hem_y": 911,
                 "garment_bbox": [0, 211, 536, 912],
                 "garment_width": 536, "fcx": 273.0, "fw": 300,
                 "components": [
                     {"name": "skirt", "branch": "skirt",
                      "px": 68189, "bbox": [0, 265, 536, 912],
                      "centroid": [253.3, 638.8], "bottom": 912,
                      "hem_minus_4": 907, "width": 536,
                      "width_line": 294.8, "is_biggest": False,
                      "centroid_in_face_box": False},
                     {"name": "bodice", "branch": "bodice",
                      "px": 82707, "bbox": [41, 607, 503, 894],
                      "centroid": [272.8, 761.5], "bottom": 894,
                      "hem_minus_4": 907, "width": 462,
                      "width_line": 294.8, "is_biggest": True,
                      "centroid_in_face_box": False}]}]}, vdrec
        # Loop cycle 363: the feature-cutouts record lands per view
        # too. Both views are the same character, so the record is
        # identical in both -- but it differs from the single view
        # in two ways the record captures: face skin IS classified
        # here as well (the views' face part exists at feature
        # time), and the features are ALSO claimed by topwear and
        # back hair, not by the face part alone -- eyewhite-l sits
        # 2,497 px in topwear, 382 px in back hair, 1,908 px in
        # face. The nose is fully claimed here (251/251 px, mostly
        # topwear) where the single view's nose is mostly unclaimed
        # (7/118). The lashes nearly vanish in the upscale (5/12 px
        # vs 490/526). The record is deterministic across identical
        # runs (probe_cycle363_post.py).
        vfcut = json.loads(vprov["feature cutouts"])
        assert vfcut == {
            "face_skin_classified": True,
            "features": {
                "eyewhite-l": {"px": 4882, "claimed_px": 4787,
                               "unclaimed_px": 95,
                               "claimed_by": {"topwear": 2497,
                                              "back hair": 382,
                                              "face": 1908}},
                "eyelash-l": {"px": 5, "claimed_px": 5,
                              "unclaimed_px": 0,
                              "claimed_by": {"back hair": 5}},
                "eyewhite-r": {"px": 4865, "claimed_px": 4740,
                               "unclaimed_px": 125,
                               "claimed_by": {"topwear": 2573,
                                              "back hair": 323,
                                              "face": 1844}},
                "eyelash-r": {"px": 12, "claimed_px": 12,
                              "unclaimed_px": 0,
                              "claimed_by": {"topwear": 11,
                                             "face": 1}},
                "nose": {"px": 251, "claimed_px": 251,
                         "unclaimed_px": 0,
                         "claimed_by": {"topwear": 214, "face": 37}},
                "mouth": {"px": 1574, "claimed_px": 1479,
                          "unclaimed_px": 95,
                          "claimed_by": {"topwear": 210,
                                         "face": 1269}},
                "blush-l": {"px": 3568, "claimed_px": 3568,
                            "unclaimed_px": 0,
                            "claimed_by": {"topwear": 498,
                                           "face": 3070}},
                "blush-r": {"px": 3542, "claimed_px": 3542,
                            "unclaimed_px": 0,
                            "claimed_by": {"topwear": 757,
                                           "face": 2785}}}}, vfcut
        # Loop cycle 364: the strand record lands per view too. The
        # upscaled sheet views exercise the branch the single view
        # never does: the line cut finds 0 separable pieces and the
        # vertical-bands fallback produces no qualifying strand
        # either, so front hair is kept as one layer (kept_as_one),
        # no strands exist, and the purity check never runs (reason
        # no-strands). Both views are the same character, so the
        # record is identical in both. The record is deterministic
        # across identical runs (probe_cycle364_post.py).
        vsrec = json.loads(vprov["hair strands detail"])
        assert vsrec == {
            "cut": {
                "ran": True, "fallback_bands": True, "n_raw": 0,
                "n_refined": 0, "n_after_merge": 0, "n_cut": 0,
                "repair_fired": False, "kept_as_one": True,
                "n_final": 0},
            "purity": {"ran": False,
                       "reason": "no-strands"}}, vsrec
        # Loop cycle 365: the footwear-rescue record lands per view
        # too. The upscaled sheet views form no leg parts either,
        # so both sides take the skip branch in both views -- the
        # same degenerate record as the single view, identical in
        # both. The live branches need a heavy run (SAM + a model).
        vfw = json.loads(vprov["footwear rescue"])
        _vskip = {"leg_px": 0, "leg_bbox": None, "leg_h": None,
                  "prior_px": None, "prior_bbox": None,
                  "prior_biggest_px": None, "conditions": None,
                  "valid": False, "rebuild": None,
                  "outcome": "skipped:no-leg", "swept": False}
        assert vfw == {"l": _vskip, "r": _vskip}, vfw
        # Loop cycle 370: the underlap-ring record lands per view
        # too. Both views are the same character, so the record is
        # identical in both (probe_cycle370_sheet.py, run twice).
        # The upscaled views form piece-split topwear (bodice +
        # skirt), so the record shows the pieces' rings instead of
        # a topwear ring -- and the family mismatch reproduces on
        # the skirt: its ring median [241,227,223] votes skin while
        # its part median [255,255,255] votes the merged
        # hair,topwear group, the same inpaint-lands-elsewhere
        # geometry as cycle 368's sleeve-r. Arm-l's ring is a
        # 8-px sliver that votes hair against a skin part median.
        # Loop cycle 407 (F1 wired): the completed face plate owns
        # the forehead band, so front hair's ring shrinks (7,253 ->
        # 5,144 px, now voting skin against the plate's skin fill)
        # and loses 103 true px inside the face box; the 103 freed
        # px let the blush-l (+6) and skirt (+4) rings grow a few
        # px. The skirt's own true_px/medians/fringe are unchanged
        # -- only its ring_px moves. Re-pinned from the wired run
        # (probe_cycle407_ring4.py, both views identical).
        # Loop cycle 421 (nearest-target rescue): the late
        # hair-column rescue now homes each column to its NEAREST
        # hair target instead of fixed-order hair-base-first, so
        # this fixture moves 4 columns where it moved 2 -- the
        # same two topwear columns now go to back hair (5,729 +
        # 5,178 px) and two previously-refused columns move too
        # (topwear 5,555 px, arm-l 5,956 px, both to back hair).
        # The skirt's ring loses 5 px where a moved column
        # bordered it (ring_px 4,769 -> 4,764, fringe 633 ->
        # 632); true_px, bbox and medians are unchanged.
        # Re-pinned from probe_cycle421_fixture.py (both views
        # identical, run twice on the fixed tree).
        # Cycle 421 completion: the fixture probe printed only
        # the skirt entry, so the arm-l / front-hair / blush-l
        # knock-ons were missed and the suite failed at this
        # assert. Full list re-pinned from
        # probe_cycle421_fixup.py (both views identical, run
        # twice, all 9 layers byte-identical across runs):
        # arm-l loses its 5,956 px hair column to back hair, so
        # true_px 14,160 -> 8,204 and both medians become skin
        # ([253,231,207], ring_family hair -> skin, fringe 0 ->
        # 8); front hair true_px 85,473 -> 85,598 (+125, ring
        # 5,144 -> 5,131, fringe 1,400 -> 1,399, ring median
        # [240,218,217] -> [240,219,217]) as the claim geometry
        # shifts after the columns move; blush-l ring 25 -> 24,
        # fringe 19 -> 20, ring median [249,177,175] ->
        # [249,176,175]. All other entries unchanged.
        # Loop cycle 424 (head-mass anchor): the late rescue now
        # judges reach against each target's HEAD MASS, so the
        # fixture's arm-l 5,956 px hair column REFUSES -- it
        # anchored only to a disconnected far mass of back hair,
        # not head hair (the provenance record shows only the two
        # head-anchored topwear columns move now, 5,729 + 5,178
        # px; the topwear 5,555 px column refuses too, but no
        # listed layer's record moves for it). Arm-l therefore
        # keeps its column: true_px 8,204 -> 14,160 and both
        # medians return to the pre-421 values (ring [218,195,173]
        # hair, part [233,213,192], fringe 8 -> 0). Re-pinned
        # from probe_cycle424_fixup.py (both views identical, all
        # other 8 entries byte-identical to the 421 fixup).
        # Loop cycle 5219 (_fill_holes exterior seed): the flood
        # was seeded at pixel (0, 0), so a foreground barrier
        # touching the border filled the border background pocket
        # it separated from the corner as if enclosed -- the
        # completed hair base claimed that pocket to the canvas
        # top (bbox [10, 0, 536, 899]) and blocked the front-hair
        # and skirt underlap rings there. Seeding on a padded
        # border, hair base is [49, 44, 510, 899], front hair's
        # ring grows 5,131 -> 6,510 px (median now votes its own
        # hair,topwear family, not skin) and skirt's 4,764 ->
        # 4,851 px; every true_px and the other five entries are
        # unchanged. Re-pinned from probe_cycle5219.py (new code
        # run twice identical; old-seed monkeypatch reproduces
        # the previous pinned record exactly).
        # Loop cycle 429 (eyewhite thin): eyewhites no longer take
        # underlap growth, so eyewhite-l (ring 4 px) and eyewhite-r
        # (ring 112 px) leave the record; the other 7 entries are
        # byte-identical to the 424 fixup (verified by
        # probe_cycle429_fixup.py, run twice, both views identical).
        vurec = json.loads(vprov["underlap rings"])
        assert vurec["underlap_px"] == 6, vurec
        assert [l["name"] for l in vurec["layers"]] == [
            "bodice", "skirt", "arm-l", "arm-r", "front hair",
            "blush-l", "blush-r"], vurec
        assert vurec["layers"] == [
            {"name": "bodice", "kind": "cutout",
             "true_px": 82707, "ring_px": 310,
             "ring_bbox": [50, 620, 411, 834],
             "ring_median_rgb": [245, 245, 245],
             "ring_family": "hair,topwear",
             "part_median_rgb": [245, 245, 245],
             "part_median_family": "hair,topwear", "fringe_px": 11},
            {"name": "skirt", "kind": "cutout",
             "true_px": 68189, "ring_px": 4851,
             "ring_bbox": [21, 261, 534, 871],
             "ring_median_rgb": [242, 228, 224],
             "ring_family": "skin",
             "part_median_rgb": [255, 255, 255],
             "part_median_family": "hair,topwear", "fringe_px": 674},
            {"name": "arm-l", "kind": "cutout",
             "true_px": 14160, "ring_px": 8,
             "ring_bbox": [87, 870, 95, 871],
             "ring_median_rgb": [218, 195, 173],
             "ring_family": "hair",
             "part_median_rgb": [233, 213, 192],
             "part_median_family": "skin", "fringe_px": 0},
            {"name": "arm-r", "kind": "cutout",
             "true_px": 15686, "ring_px": 521,
             "ring_bbox": [40, 559, 469, 870],
             "ring_median_rgb": [236, 228, 219],
             "ring_family": "skin",
             "part_median_rgb": [236, 228, 219],
             "part_median_family": "skin", "fringe_px": 243},
            {"name": "front hair", "kind": "cutout",
             "true_px": 85598, "ring_px": 6510,
             "ring_bbox": [11, 0, 529, 605],
             "ring_median_rgb": [248, 248, 247],
             "ring_family": "hair,topwear",
             "part_median_rgb": [252, 250, 249],
             "part_median_family": "hair,topwear",
             "fringe_px": 1444},
            {"name": "blush-l", "kind": "cutout",
             "true_px": 3571, "ring_px": 24,
             "ring_bbox": [123, 468, 164, 526],
             "ring_median_rgb": [249, 176, 175],
             "ring_family": "hair",
             "part_median_rgb": [250, 177, 175],
             "part_median_family": "hair", "fringe_px": 20},
            {"name": "blush-r", "kind": "cutout",
             "true_px": 3542, "ring_px": 35,
             "ring_bbox": [384, 453, 408, 526],
             "ring_median_rgb": [239, 171, 168],
             "ring_family": "hair",
             "part_median_rgb": [250, 177, 175],
             "part_median_family": "hair", "fringe_px": 14}], vurec


def test_sheet_resplit_removes_stale_root_layer_files():
    # Loop cycle 2026-11-27 (513): the 512 follow-up -- split_image's
    # layers/ is wired, but split_sheet's ROOT layers/ was only ever
    # appended to (the per-view dirs are replaced by _replace_dir, so
    # only the root dir held stale files). A planted stale root layer
    # PNG must be gone after the re-split, while a non-PNG bystander
    # in layers/ is left alone and every remaining PNG is named by
    # the new manifest.
    from amvcharsplit import backends
    tmp = tempfile.mkdtemp(prefix="amvcharsplit_dump_sheet_stale_")
    src = _build_sheet(os.path.join(tmp, "sheet.png"))
    out = os.path.join(tmp, "result")
    real = backends.BiRefNetOnnx
    backends.BiRefNetOnnx = _FakeBiRefNet
    try:
        partsplit.split_sheet(
            src, out, remove_bg=False, cut_hair=True, complete_hidden=True,
            detect_face=False, use_sam=False)
    finally:
        backends.BiRefNetOnnx = real
    stale = os.path.join(out, "layers", "L999_old_layer.png")
    Image.new("RGBA", (10, 10), (255, 0, 0, 255)).save(stale)
    bystander = os.path.join(out, "layers", "notes.txt")
    with open(bystander, "w") as f:
        f.write("not a layer file\n")
    backends.BiRefNetOnnx = _FakeBiRefNet
    try:
        manifest = partsplit.split_sheet(
            src, out, remove_bg=False, cut_hair=True, complete_hidden=True,
            detect_face=False, use_sam=False)
    finally:
        backends.BiRefNetOnnx = real
    assert not os.path.exists(stale), \
        "stale root layer file survived re-split"
    assert os.path.exists(bystander), "non-PNG bystander must be untouched"
    kept = {os.path.basename(r["file"]) for r in manifest["layers"]}
    on_disk = set(os.listdir(os.path.join(out, "layers")))
    assert on_disk - kept == {"notes.txt"}, on_disk - kept
    assert "L999_old_layer.png" in manifest["provenance"][
        "stale layer files removed"]


def test_sheet_writes_no_dumps_by_default():
    from amvcharsplit import backends
    tmp = tempfile.mkdtemp(prefix="amvcharsplit_dump_sheet_off_")
    src = _build_sheet(os.path.join(tmp, "sheet.png"))
    out = os.path.join(tmp, "result")
    real = backends.BiRefNetOnnx
    backends.BiRefNetOnnx = _FakeBiRefNet
    try:
        partsplit.split_sheet(
            src, out, remove_bg=False, cut_hair=True, complete_hidden=True,
            detect_face=False, use_sam=False, dump_intermediates=False)
    finally:
        backends.BiRefNetOnnx = real
    views_root = os.path.join(out, "views")
    views = sorted(d for d in os.listdir(views_root)
                   if os.path.isdir(os.path.join(views_root, d)))
    assert len(views) == 2, views
    for v in views:
        vdir = os.path.join(views_root, v)
        assert not os.path.exists(os.path.join(vdir, "_dump_fg.png"))
        assert not os.path.exists(os.path.join(vdir, "_dump_preclaim"))
        assert not os.path.exists(os.path.join(vdir, "_dump_presanity"))
        assert not os.path.exists(os.path.join(vdir, "_dump_precarve"))
        # Loop cycle 352: no pre-cut mask, no carve vote report.
        assert not os.path.exists(
            os.path.join(vdir, "_dump_front_precut.png"))
        vman = json.load(open(os.path.join(vdir, "manifest.json")))
        vprov = vman.get("provenance", {})
        assert "face hair carve vote" not in vprov, vprov
        assert "face hair carve protos" not in vprov, vprov
        # Loop cycle 354: no hair-guard mask, no arm-zone record.
        assert not os.path.exists(
            os.path.join(vdir, "_dump_hair_guard.png"))
        assert "arm zones candidates" not in vprov, vprov
        # Loop cycle 355: no completion-hole masks, no record.
        assert not [f for f in os.listdir(vdir)
                    if f.startswith("_dump_completion_hole_")], vdir
        assert "completion holes" not in vprov, vprov
        # Loop cycle 356: no hair_all mask, no underlay record.
        assert not os.path.exists(
            os.path.join(vdir, "_dump_hair_all.png"))
        assert "hair base underlay" not in vprov, vprov
        # Loop cycle 357: no face_full / face_hole masks, no
        # face-cleaning record.
        assert not os.path.exists(
            os.path.join(vdir, "_dump_face_full.png"))
        assert not os.path.exists(
            os.path.join(vdir, "_dump_face_hole.png"))
        assert "face cleaning holes" not in vprov, vprov
        # Loop cycle 359: no claim-regions record.
        assert "claim regions" not in vprov, vprov
        # Loop cycle 361: no colour-family-groups record.
        assert "colour family groups" not in vprov, vprov
        # Loop cycle 363: no feature-cutouts record.
        assert "feature cutouts" not in vprov, vprov
        # Loop cycle 364: no hair-strands-detail record.
        assert "hair strands detail" not in vprov, vprov
        # Loop cycle 365: no footwear-rescue record.
        assert "footwear rescue" not in vprov, vprov
        # Loop cycle 370: no underlap-rings record.
        assert "underlap rings" not in vprov, vprov


if __name__ == "__main__":
    # test_split is imported for its fixture; exclude the module itself.
    fns = [v for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} tests passed")
