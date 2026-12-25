"""Foreign-cluster carve/re-home prototype (audit B7).

B1 (debris.py) decides DETACHED components.  The recurring
stored defect B7 targets is different: a foreign colour
cluster CONNECTED to (or embedded in) a body/garment layer --
hair-coloured mass riding footwear, topwear, arm, leg or
skirt -- so component analysis sees one piece and strict QA
can only flag dominant-family contamination.  This prototype
replays cluster carving on a COPY of stored layers (the
result folder is never modified by the judge; split applies
clean-piece carves only behind --clean-foreign):

- Donors: footwear / topwear / sleeve / arm / leg /
  bottomwear (skirt) / hands / collar / bodice / belt /
  headwear layers, per view -- every emitted body skin /
  garment / worn-accessory class except face/neck (their own
  prototypes) and glasses (a face stroke).  Collar/bodice are
  topwear pieces and hands is skin like arm, so a hair mass
  fused to any of them is the same defect as one fused to
  topwear/arm; before cycle 5224 they were silently never
  judged (49 bodice + 39 collar + 30 headwear + 4 belt layers
  in stored manifests).
- Donor prototype colour = median of the donor's largest
  component (B1's lesson: if the main mass is itself the
  foreign one, distances invert -- main share is reported so
  that case is visible, and clusters then land unresolved
  rather than carved wrongly).  Exception (cycle 5361): a
  skin-kind donor (leg/arm/hands) whose median is far from
  the face skin anchor while >=10% of its px match that
  anchor takes the anchor as its own colour -- John's leg-l
  is torso + skirt + leg, so the garment median made the
  correct lower-leg skin read foreign; a tights leg under
  the share line keeps its median.  The garment mass that
  then has no honest receiver (cycle 5362: it colour-matched
  the much smaller footwear-l/r through the navy sock, so it
  was withheld receiver-too-small inside the leg) is cut to
  its OWN garment piece section instead of staying labelled
  leg -- topwear piece when its bbox top is in the torso
  zone (within half a face height below the chin), else
  bottomwear piece; never footwear.  Fused garment sections
  (jacket + skirt + sock) may still ride the piece; that is
  named on the record, not laundered by the garment name.
  Cycle 5363: when that cut cluster is a leg donor's garment
  mass joined to a sock only by a long thin bridge of outline
  strokes over visible donor skin (John's skirt-to-sock
  bridges: 64 rows / 207px and 51 rows / 168px, row width
  <= 6 against garment widths 72-93), the cluster is cut as
  TWO sections -- the upper garment piece and its own
  hosiery-l/r sock section -- and the bridge strokes stay in
  the leg donor as unresolved, since they outline the skin
  leg between the sections and belong to neither garment.
  Without donor skin in the bridge rows (a long dress's thin
  waist) nothing splits: one cut piece, as before.
  Cycle 5364: the remaining topwear cut mass may still fuse
  jacket + skirt (John's piece 02, 8,862px); a short hem
  pinch (rows 250-251, width 72 -> 36/38 -> 62) between two
  wide masses below the torso zone splits it at the seam --
  topwear above, its own bottomwear piece from the pinch
  rows down.  A gradual waist dip or monotonic A-line flare
  pinch and stay one piece -- no seam is invented.
  Cycle 5365: the same garment may be cut in halves from
  two donors (John's skirt: bottomwear piece 01 from leg-l
  and piece 02 from leg-r, touching along 100px, zero
  overlap, same median colour -- one skirt emitted as two
  piece sections).  Same-base garment cut parts from
  DIFFERENT donors in one apply that touch, do not overlap,
  share a median colour and overlap in y reunify into ONE
  piece section; parts from one donor (deliberate bridge /
  seam splits) and sided hosiery never reunify.  Cycle 5366:
  the same garment may be split across STAGES (John's
  jacket: topwear piece 01 sleeves/shoulders cut from neck
  by neck-clean, torso cut here from leg-l, touching 135px,
  zero overlap, same median) -- a cut group tiling an
  existing same-base piece section under the same guards
  joins that section instead of creating piece NN+1; never
  the base garment plate, never a piece split from the same
  donor, ambiguous matches merge into neither.  Cycle
  5368: split runs this stage a second time after
  neck-clean when both --clean-foreign and --clean-neck
  are on -- cycle 5367's fresh split showed the early
  pass alone cannot cut the leg garment masses, because
  the neck-cut topwear piece they border does not exist
  yet at foreign time (cut_px 0 fresh vs 14,972px when
  foreign was applied last on the chained copy).
  Cycle 5369: cutting the garment mass out leaves its
  detail behind in the skin donor -- John's leg-l/leg-r
  kept the skirt's pleat line art (dark strokes inside
  the skirt's span, the skirt piece showing white pleat
  gaps), because near-black line art is excluded from
  carve candidacy.  (The bow ribbons stay: at claim
  alpha they are one 1,527px component fused with the
  clasped-hands skin mass, over the detail cap.)  A leftover
  component of a cut donor that is not skin-coloured
  (far from the donor's largest-component median, so
  hands/thigh masses stay), is detail-sized, overlaps
  no target, and touches one cut/reunified garment
  section dominantly joins that section in source
  colours -- the garment's own line art and trim belong
  to the garment section, not the leg.  Cycle 5372: the
  section it borders may already exist from an earlier
  stage -- John's separate jacket outline fragments
  (39px in 2 components; the rest of the outline/cuff
  detail is diagonally fused to the clasped-hands mass
  under 8-connectivity and stays, named) border only
  topwear piece 01, cut from neck by neck-clean and
  reunified with the leg-l torso, so they stayed in
  leg-l while the jacket lacked that outline.  A leftover detail
  component may join a pre-existing garment piece section
  when its donor was cut for that section (recorded
  split_from_all) or is cut in this apply, and its colour
  is garment-plausible: near the section median, dark
  outline, or neutral light cuff.  Saturated foreign
  colour touching the piece (a green strand against the
  navy jacket) stays in the donor.
  Cycle 5370: the bow ribbons themselves are not a
  leftover component -- they are colour clusters INSIDE
  the clasped-hands component of leg-l (93 + 51px red
  tails, median ~(159,80,83)), far from the skin anchor
  and from every receiver median (the navy jacket they
  belong to included), so colour matching left them
  foreign-unresolved in the leg.  A saturated accent-trim
  cluster in a skin-kind donor below the chin, far from
  skin and hair medians, that touches one garment-family
  section dominantly with zero overlap joins that
  section: accent trim belongs to the garment it borders,
  not to the skin it is fused with.  Hair-coloured masses
  and trim touching no garment section stay unresolved in
  the donor.  Cycle 5373: the white cuffs left by 5370 are
  the same defect in neutral colour -- John's cuff bands
  (35 + 31px, medians ~(193,191,204)/(205,199,207)) are
  colour clusters inside the clasped-hands component of
  leg-l, but neutral light sits inside the far-from-donor
  line (~56 from the thigh-skin prototype), so they never
  read foreign at all.  Skin highlight is warm (R-B ~39);
  cuff white/grey is neutral-to-blue (spread <= 30, blue
  within 10 of red).  A neutral cuff cluster in a
  skin-kind donor below the chin, far from hair medians,
  touching one garment-family section dominantly with
  zero overlap joins that section: the cuff belongs to
  the sleeve it borders, not the leg it is fused into.
  Warm skin highlight and cuff touching no garment
  section stay in the donor.
  Cycle 5374: the skirt spike named since cycle 5365
  is the jacket's right front panel -- John's
  bottomwear piece 01 carries an 860px narrow column
  (rows 208-249, width <= 42) above the pleated skirt
  (row 250 widens 42 -> 96), touching topwear piece 01
  along 255px with zero overlap and median colour
  distance ~12, while the jacket section lacks that
  panel.  Colour cannot separate it (jacket and skirt
  share navy), shape can: a garment piece section
  whose narrow top column sits above a widening row,
  touching one other-family garment section
  dominantly with near colour and zero overlap, gives
  the column to that section in source colours.  A
  gradual flare, a column touching no garment section,
  an off-colour column and the base garment plate
  stay put.
  Cycle 5371: the inverse inversion -- a garment donor
  that is itself hair debris.  John's base topwear is
  160px of green strand fragments (largest component
  100px, median (60,162,38)) while the real jacket is
  topwear piece 01 (9,613px navy, median distance 105);
  the donor prototype IS the hair colour, so nothing in
  it reads foreign and the strand riding front hair
  piece 02 stays labelled topwear.  A fragmented
  garment-family donor whose prototype matches a larger
  hair section and is far from every same-family garment
  section is debris, not a garment: its components that
  match that hair colour, are far from the garment
  family, and touch/overlap one hair section dominantly
  join that section in source colours.  A coherent
  same-colour garment (main share high), a donor with no
  same-family reference section, and components touching
  no hair section stay put -- a green jacket is not
  rehomed as hair on colour alone.
  Cycle 5375: the 60px remainder specks that rule left
  (crop-probed): a 25px strand sliver whose median is
  hair shadow because 15 of its px are dark outline
  (10px exact hair colour), a 19px exact-hair-colour
  strand tip 4.5px below the lock touching only the
  jacket, and a 16px brown hair-outline sliver touching
  only hair sections.  The donor also no longer
  qualifies on its largest-component prototype (that
  component IS the shadow speck); its overall median is
  the exact hair colour.  Speck components (8-40px) of a
  qualified debris donor now move on per-pixel evidence:
  >= 1/3 of px within hair-colour distance (outline-mixed
  strand), a dark outline-toned speck touching only hair
  sections, or an >= 80% hair-colour tip within 6px of
  the lock.  A garment-coloured speck, an outline speck
  touching a garment, and a hair-colour speck far from
  every hair section stay.
  Cycle 5378: a skin limb section may fuse two skin
  masses by label alone -- John's leg-l is the thigh
  (2,156px, rows 315-419) plus a second major skin mass
  (1,164px, rows 135-205, chest height) with a 110-row
  gap between them, so moving the leg moves both.  A
  major component (>= 100px, >= 10% of the donor) of a
  leg/arm base section whose bbox is vertically disjoint
  from the largest component by >= 20 rows and whose
  median matches the donor skin colour is cut to its own
  sided piece section (``leg-l piece 01``) in source
  colours -- separated, never renamed hands/arm (B2
  verdict pending).  A second mass overlapping the main
  mass in y (full-body leg-r: 2,078px crossing mass) and
  an off-colour mass stay in the donor.
- A claimed px (alpha > 12, QA's line) is a carve candidate
  when it is far from the donor prototype (> 70 median-RGB
  distance) AND close to a different-family same-view
  receiver's prototype (<= 60, and at least 30 closer than
  the donor).  Receiver choice is per cluster, colour +
  geometry (score = colour dist + 2*gap px, same-side bias,
  gap <= 40px): colour alone named iris/eyelash, then
  footwear-l, for dark topwear/arm masses -- dark hair,
  dark boots and line art share medians -- while strict
  touching named nothing (embedded clusters are ringed by
  donor px).  Scene layers, the hair base (B4's underlay)
  and face-feature layers are never receivers.
- Line art is never carved: near-black px (luminance <= 45)
  are excluded from candidacy and counted, and a candidate
  cluster that is thin everywhere (max distance-transform
  <= 1.5px -- an outline or edge shade, not a mass) is kept
  as unresolved-thin.  Hair-coloured outline must not be
  rehomed as hair.
- Candidate px are assigned to their best receiver, then
  clustered (connected components per receiver); clusters
  >= 20px are carved, smaller ones stay unresolved.
- Far-from-donor px with no receiver match (shading bands,
  detail) are kept; clusters >= 20px of them are reported
  foreign-unresolved, never silently absorbed.
- DONOR PROOF (the audit's requirement): after carving, the
  donor remainder is measured -- components before/after,
  largest-component share, second mass, enclosed-hole px
  before/after -- and verdicted ``clean-piece`` /
  ``carve-splits-donor`` / ``still-fragmented`` /
  ``no-foreign-cluster``.  A carve that splits the donor is
  reported as such, not dressed as a clean piece.
- Accounting asserted per donor: claimed = kept-own +
  carved + foreign-unresolved (line-art px are a counted
  subset of kept-own).

Outputs under ``out_dir``: per-view tinted composite (donor
kept grey, carved red, foreign-unresolved yellow),
``cleaned/`` donor copies with carved px removed,
``rehomed/`` additions per receiver in original colours,
and ``report.json``.  Colour is median-RGB distance, a blunt
instrument -- grey shading / pale highlights can sit near
several medians, which is why margins, the thin-cluster
guard and unresolved exist.  A named receiver is a
colour-match proposal, not a proven home.

Wired into split behind ``--clean-foreign`` (loop cycle
5303, research queue item 2 second wiring step, Batch B
dependency order after debris): ``apply_foreign_carve``
runs the judge on the written layers and applies a donor's
carve only when the donor proof verdicts the remainder
``clean-piece`` -- a ``carve-splits-donor`` or
``still-fragmented`` carve is withheld whole, its pixels
staying visible in the donor, because shipping a donor the
carve just split (or one already in pieces) as a cleaned
section would dress the defect as progress.  A donor is
also withheld whole when any carved cluster does not touch
its receiver (gap > 1.5px): stored-output measurement
(cycle 5303) caught a footwear sole-highlight strip
colour-matching back hair 2px away and landing as a
detached strip at foot level, and a skirt cluster landing
detached above leg-l -- a colour match that does not touch
its named home is not a home.  Speck components (<=5px)
the carve itself creates in the donor (donor-colour islands
the foreign mass enclosed) drop with the carve, counted;
pre-existing specks stay.  Receivers gain the carved px
only where they do not already claim, so a completed
receiver's redraw is never painted over.
Default off; the stored baselines are unchanged until a
heavy re-split opts in.  The judge refusing
(unknown/joined/unusable layers) means nothing is applied.

``python -m amvcharsplit foreign-carve <result_dir>
[--out DIR] [--json]`` (default out:
``<result_dir>_foreign_carve/`` beside the result folder).

Unusable inputs are named problems, never carved (loop
cycle 5202, mirroring debris 5196 / neck-clean 5197 /
face-plate 5198 / hair-base 5199 / hair-purity 5200 /
strand-sep 5201): a list manifest, string layers/layer and
an int layer name crashed the carve with AttributeError, a
nameless layer was silently carried as "?", an alpha-less
flattened donor converted to a full-canvas opaque slab and
read no-foreign-cluster at 10000px while an alpha-less
receiver slab took carved px unnamed, a thumbnail donor
listed first set the view shape so the healthy receiver was
silently dropped (and a thumbnail receiver made the healthy
donor the layer skipped), the recorded canvas was ignored,
two layers named "footwear-l" double-judged the donor and
double-counted the receiver, two donors sharing a basename
(layers/a/x.png, layers/b/x.png) silently overwrote each
other's cleaned copy, and an unreadable manifest wrote no
report.json.  Plates must be regular files, decodable,
canvas-sized (or the view's modal plate size when the
canvas record is unusable, itself a named problem) and
carrying alpha; excluded plates are neither donors nor
receivers, duplicate names keep the first usable plate,
cleaned copies are disambiguated, and the healthy donor
still carves.  report.json is written even when nothing
carves.

An unknown layer (a user-combined "front hair combined", a
bare "hair", a lookalike) is a named problem, never silently
dropped or judged as a view of its own (loop cycle 5269,
mirroring eye-stack 5268 / neck-clean 5267 / face-plate
5266): it parses with no view and no family, so it invented
an empty single view beside the sheet's real views while
the layer itself went unnamed -- both stored sheet combine
proofs carry exactly that spurious view with problems [] --
an unknown ``_inpainted`` twin was silently counted as a
routine excluded twin, and a combined-only manifest read
problems [] beside an empty view, a clean pass for a joined
piece.  An unusable unknown plate is named only for its
plate, a duplicate keeps its duplicate naming; with no
judgeable view left the omission is named beside the
unknown.

A join recorded under a known name (``footwear-l``
combined_from footwear-l+leg-l, or kind ``combined``, loop
cycle 5288, mirror of strict QA gate 10 / neck-clean +
eye-stack 5287) is named too and excluded from every role
-- donor, receiver and view formation alike; it carved and
received clean with problems [].  A single-constituent
combine is a rename and stays clean; a joined-only donor
names the omission beside it.
"""
import json
import os
import re

from .neckclean import _canvas_size
from .taxonomy import CLASSES, parse_layer_name

CLAIM_ALPHA = 12
DONOR_BASES = ("footwear", "topwear", "sleeve", "arm", "leg",
               "bottomwear", "hands", "collar", "bodice",
               "belt", "headwear", "hosiery")
SCENE_BASES = ("background", "prop")
# Face-feature layers are never receivers for a body/garment
# donor: their dark medians colour-match any hair/line mass
# (first full-body replay named iris-r/eyelash-r as receivers
# for 1,642px of topwear/arm/leg clusters -- anatomically
# absurd; the mass is hair or shading, and if no hair-family
# layer matches it must stay unresolved, not move to an eye).
FEATURE_BASES = ("iris", "eyewhite", "eyelash", "eyebrow",
                 "nose", "mouth", "blush", "glasses", "ear")
# The face plate is a skin-colour receiver, but skin mostly
# below its claimed bottom (the chin line) is neck/arm/hand/
# torso skin, never face: cycle 5360 judge replay on John's
# chained output named face as receiver for a 601px skin mass
# in leg-l below the chin and 150px in the neck-cut topwear
# piece, which would fuse body skin into the face section.
# Such a cluster stays unresolved-skin-below-chin in its
# donor (hands verdict B2 pending, so it is not renamed arm/
# hand either) unless a body-skin receiver honestly matches.
HEAD_RECEIVER_BASES = ("face",)
# Skin-kind donors (leg/arm/hands) whose largest mass is a
# fused garment invert the median prototype: cycle 5361 crop
# replay on John's chained output showed leg-l = torso +
# skirt + one leg and leg-r = skirt + leg, so the navy
# garment read as "own" and the correct lower-leg skin
# (1,714px / 1,719px) read as foreign-unresolved.  When such
# a donor's median is far from the face skin anchor yet a
# substantial share of its px match that anchor, the anchor
# is the donor's own colour and the garment mass is the
# foreign cluster.  A tights/hosiery leg (garment colour is
# the leg, skin only a thigh sliver under the share line)
# keeps its median prototype.
SKIN_ANCHOR_BASES = ("leg", "arm", "hands")
SKIN_ANCHOR_MIN_SHARE = 0.10
# Cut-to-own-piece disposition (cycle 5362, neck-clean
# 5354 precedent): a garment-colour cluster in a skin-anchor
# donor whose only colour receiver is smaller than the
# cluster (John's navy torso/skirt/sock mass naming the
# footwear through the sock) is not footwear and not leg.
# It becomes its own topwear/bottomwear piece when it is a
# real mass (>= 50px, not thin) with border contact to a
# garment-family section; the base is chosen by where the
# mass starts (torso zone vs below), never by the footwear
# colour match.  A hair-colour cluster naming a small hair
# receiver does not qualify -- only garment/footwear
# receivers prove garment colour.
CUT_MIN_PX = 50
CUT_MIN_CONTACT = 10
CUT_RECEIVER_BASES = ("topwear", "sleeve", "collar",
                      "bodice", "bottomwear", "belt",
                      "footwear", "headwear")
GARMENT_FAMILIES = ("topwear", "bottomwear")
# Limb-mass separation (cycle 5378, see module docstring):
# a second major skin mass in a leg/arm base section,
# vertically disjoint from the main mass, is its own
# piece section, not part of the limb it is labelled as.
LIMB_SPLIT_BASES = ("leg", "arm")
LIMB_SPLIT_MIN_PX = 100
LIMB_SPLIT_MIN_SHARE = 0.10
LIMB_SPLIT_MIN_Y_GAP = 20
LIMB_SPLIT_MAX_COLOUR_DIST = 60
# Bridge split of a cut cluster (cycle 5363, see module
# docstring): a leg donor's garment cluster whose upper mass
# (jacket/skirt) reaches a lower mass (sock) only through a
# long run of thin rows over donor skin is two sections
# fused by outline strokes, not one garment piece.  The
# guards keep a real narrow garment column whole: the bridge
# is at most 5% of the cluster, both masses are real and
# each mostly one component, and donor skin must show in the
# bridge rows (a dress waist has no skin between sections).
BRIDGE_MAX_WIDTH_FRAC = 0.10
BRIDGE_MIN_ROWS = 16
BRIDGE_MIN_HEIGHT_FRAC = 0.12
BRIDGE_MAX_PX_FRAC = 0.05
BRIDGE_MIN_SKIN_PX = 50
# Hem-seam split of a topwear cut cluster (cycle 5364):
# John's topwear piece 02 after the bridge split was still
# jacket + skirt fused (8,862px, rows 146-322).  The crop
# shows the jacket hem at rows 250-251, where the row width
# pinches 72 -> 36/38 -> 62 (the hem gap above the pleated
# skirt) between two wide masses of 4,461 / 4,401px.  A
# short pinch run (<= 3 rows, each <= 60% of the widest row
# in the 15 rows either side) below the torso zone, with
# both masses real and each mostly one component, is the
# jacket/skirt seam: above stays topwear, pinch rows and
# below become their own bottomwear piece.  A gradual waist
# dip (John's rows 190-200, 36px against a 47px upper max,
# ratio 0.77) and a monotonic A-line flare have no such
# pinch and stay one piece -- no seam is invented.
SEAM_MAX_ROWS = 3
SEAM_MAX_WIDTH_FRAC = 0.60
SEAM_REF_ROWS = 15
SEAM_MIN_MASS_FRAC = 0.15
# Same-garment reunification of cut parts (cycle 5365, see
# module docstring): John's skirt was cut as bottomwear
# piece 01 (4,401px from leg-l) + piece 02 (3,722px from
# leg-r) -- halves of one garment, touching 100px, zero
# overlap, medians (65,65,82)/(65,64,81).  Guards: same
# garment base and view, different donors, a real touching
# border (not a corner kiss), no claimed overlap (overlap
# would mean double-cover plates, not tiling halves),
# median colours close, and y ranges overlapping by at
# least half the shorter part (a skirt and a same-colour
# top cut from different legs at different heights stay
# separate sections).
REUNIFY_MIN_TOUCH_PX = 10
REUNIFY_MAX_COLOUR_DIST = 40.0
REUNIFY_MIN_Y_OVERLAP_FRAC = 0.5
# Cut-donor leftover detail rehome (cycle 5369, see module
# docstring): pleat line art / bow trim left in John's
# leg donors after the garment cut.  Detail-sized only
# (a second garment mass is a cut decision, not detail),
# non-skin (far from the donor's own largest-component
# median -- hands and thigh stay in the leg, B2 verdict
# pending), and one garment section must dominate the
# touching border or the component stays where it is.
LEFTOVER_MIN_PX = 8
LEFTOVER_MAX_FRAC = 0.05
LEFTOVER_MIN_TOUCH_PX = 10
LEFTOVER_MIN_TOUCH_SHARE = 0.6
# Pre-existing-section leftover (cycle 5372): colour guard
# for joining a garment piece cut in an earlier stage --
# near the section median, dark outline (John's jacket
# fragments median max channel <= 67), or neutral light
# cuff (median (179,178,186)); saturated foreign colour
# stays in the donor.
LEFTOVER_EXISTING_MAX_COLOUR_DIST = 70.0
LEFTOVER_OUTLINE_MAX_CHANNEL = 90.0
LEFTOVER_CUFF_MIN_CHANNEL = 140.0
LEFTOVER_CUFF_MAX_SPREAD = 30.0
# Accent-trim rehome (cycle 5370, see module docstring):
# John's red bow tails in leg-l.  Saturation separates
# accent trim (bow median channel spread ~79) from skin
# shading and white cuffs; the touching garment section
# must dominate the border like the leftover rule.
TRIM_MIN_SATURATION = 60.0
TRIM_MIN_TOUCH_PX = 10
TRIM_MIN_TOUCH_SHARE = 0.6
# Neutral cuff-trim rehome (cycle 5373, see module
# docstring): John's white cuffs fused with the clasped
# hands in leg-l.  Neutral-to-blue light separates cuff
# (spread <= 30, B >= R - 10, min channel >= 140) from
# warm skin highlight (R - B ~39); the touching garment
# section must dominate the border like the trim rule.
CUFF_MIN_CHANNEL = 140.0
CUFF_MAX_SPREAD = 30.0
CUFF_MAX_RED_BIAS = 10.0
CUFF_MIN_TOUCH_PX = 10
CUFF_MIN_TOUCH_SHARE = 0.6
# Hair-debris garment donor (cycle 5371, see module
# docstring): John's base topwear is green strand debris
# while the jacket lives in topwear piece 01.  Fragmented
# (no dominant mass), prototype close to a larger hair
# section and far from every same-family garment section;
# only components matching the hair colour and touching
# one hair section dominantly move.
HAIR_DEBRIS_MAX_MAIN_SHARE = 0.75
HAIR_DEBRIS_MAX_COLOUR_DIST = 30.0
HAIR_DEBRIS_MIN_TOUCH_PX = 10
HAIR_DEBRIS_MIN_TOUCH_SHARE = 0.6
# Hair-debris speck remainder (cycle 5375, see module
# docstring): outline-mixed strand sliver, detached
# strand tip near the lock, hair-outline sliver touching
# only hair.  Per-pixel hair-colour share, not the
# outline-skewed median, is the evidence.
HAIR_DEBRIS_SPECK_MIN_PX = 8
HAIR_DEBRIS_SPECK_MAX_PX = 40
HAIR_DEBRIS_SPECK_HAIR_SHARE = 1.0 / 3.0
HAIR_DEBRIS_TIP_SHARE = 0.8
HAIR_DEBRIS_TIP_MAX_GAP = 6.0
HAIR_DEBRIS_OUTLINE_MAX_CHANNEL = 110.0
# Garment column rehome (cycle 5374, see module
# docstring): John's bottomwear piece 01 carries the
# jacket's right front panel as an 860px narrow column
# above the skirt widening row, touching topwear
# piece 01 dominantly.  Shape, not colour (shared
# navy), separates the column from the skirt.
COLUMN_MIN_HEIGHT = 25
COLUMN_MIN_PX = 200
COLUMN_MAX_WIDTH_FRAC = 0.45
COLUMN_MIN_WIDENING_FRAC = 0.55
COLUMN_MIN_WIDENING_RATIO = 2.0
COLUMN_MAX_COLOUR_DIST = 40.0
COLUMN_MIN_TOUCH_PX = 10
COLUMN_MIN_TOUCH_SHARE = 0.6
# Same-side receivers win near-ties: both boots share a
# colour, so leg-r's boot mass named footwear-l on colour
# alone.  Bias is assignment-only; recorded distances are
# the true colour distances.
SIDE_BIAS = 10.0
MAX_RECEIVER_GAP = 40.0
FAR_FROM_DONOR = 70.0
NEAR_RECEIVER = 60.0
MARGIN = 30.0
CLUSTER_MIN_PX = 20
LINE_ART_LUM = 45.0
THIN_MAX_EDT = 1.5


def _load_manifest(result_dir):
    try:
        with open(os.path.join(result_dir, "manifest.json")) as f:
            return json.load(f), None
    except (OSError, ValueError, TypeError) as e:
        return None, f"manifest.json unreadable: {e}"


def _write_report(report, out_dir):
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)


def _unknown_problem(name):
    return (f"{name}: unknown taxonomy class -- a combined "
            "or lookalike layer is not a donor or receiver, "
            "and its pixels are unaccounted in this report")


def _joined_problem(name, layer):
    """Gate 10's joined test (cycle 5288): a recorded combine
    of several distinct constituents, or kind "combined"
    without a single constituent, is a joined piece even
    under a known name; a single-constituent combine is a
    rename and stays clean."""
    constituents = layer.get("combined_from")
    joined = (isinstance(constituents, list)
              and len({repr(c) for c in constituents}) > 1) \
        or (layer.get("kind") == "combined"
            and not (isinstance(constituents, list)
                     and len(constituents) == 1))
    if not joined:
        return None
    src = (f" of {constituents}"
           if isinstance(constituents, list) and constituents
           else "")
    return (f"{name}: combined layer{src} -- a joined "
            "piece, not its own section; not a donor or "
            "receiver, and its pixels are unaccounted in "
            "this report")


def _family(base):
    return CLASSES[base][0] if base in CLASSES else None


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def _components(mask):
    """[(px, slices, crop)] largest first."""
    import numpy as np
    from scipy import ndimage
    if not mask.any():
        return []
    lab, _n = ndimage.label(mask, structure=np.ones((3, 3)))
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        crop = lab[sl] == i
        out.append((int(crop.sum()), sl, crop))
    return sorted(out, key=lambda c: -c[0])


def _hole_px(mask):
    """Enclosed background px inside the mask (holes)."""
    import numpy as np
    from scipy import ndimage
    if not mask.any():
        return 0
    filled = ndimage.binary_fill_holes(mask)
    return int((filled & ~mask).sum())


def _median_colour(rgba, mask):
    import numpy as np
    if not mask.any():
        return None
    return np.median(rgba[..., :3][mask].astype(np.float32), axis=0)


def _bridge_split(full, skin_mask):
    """Split a cut cluster at a thin bridge over donor skin.

    ``full`` is the cluster mask in donor-crop coordinates,
    ``skin_mask`` the donor's own skin-anchor px in the same
    crop.  Returns None, or a dict with crop-coordinate row
    run ``rows`` (start, stop), ``above`` / ``below`` /
    ``bridge`` masks and the donor-skin px in the bridge
    rows.  The longest qualifying run wins."""
    import math

    import numpy as np
    px = int(full.sum())
    widths = full.sum(axis=1)
    rows_with = np.nonzero(widths)[0]
    if not px or not len(rows_with):
        return None
    max_w = int(widths.max())
    if max_w < 20:
        return None
    thin_max = max(4, math.ceil(BRIDGE_MAX_WIDTH_FRAC * max_w))
    height = int(rows_with[-1]) - int(rows_with[0]) + 1
    min_rows = max(BRIDGE_MIN_ROWS,
                   math.ceil(BRIDGE_MIN_HEIGHT_FRAC * height))
    best = None
    y = 0
    while y < len(widths):
        if not 0 < widths[y] <= thin_max:
            y += 1
            continue
        start = y
        while y < len(widths) and 0 < widths[y] <= thin_max:
            y += 1
        stop = y
        if stop - start < min_rows:
            continue
        above = full.copy()
        above[start:] = False
        below = full.copy()
        below[:stop] = False
        bridge = full.copy()
        bridge[:start] = False
        bridge[stop:] = False
        above_px, below_px = int(above.sum()), int(below.sum())
        bridge_px = int(bridge.sum())
        if above_px < max(200, 0.05 * px) \
                or below_px < max(100, 0.03 * px) \
                or bridge_px > BRIDGE_MAX_PX_FRAC * px:
            continue
        skin_px = int(skin_mask[start:stop].sum())
        if skin_px < BRIDGE_MIN_SKIN_PX:
            continue
        # Each side must be mostly one mass, not debris the
        # bridge happens to thread through.
        if _components(above)[0][0] < 0.8 * above_px \
                or _components(below)[0][0] < 0.8 * below_px:
            continue
        cand = {"rows": (int(start), int(stop)),
                "above": above, "below": below,
                "bridge": bridge, "skin_px": skin_px}
        if best is None or stop - start > \
                best["rows"][1] - best["rows"][0]:
            best = cand
    return best


def _seam_split(full, min_seam_row, face_h):
    """Split a topwear cut mask at a jacket-hem pinch.

    ``full`` is the mask in donor-crop coordinates;
    ``min_seam_row`` is the first crop row a seam may start
    at (below the torso zone) and ``face_h`` scales the
    minimum mass heights.  Returns None, or a dict with
    crop-coordinate ``rows`` (pinch start, stop), ``above``
    / ``below`` masks (pinch rows go below, with the
    skirt) and the pinch/reference widths.  The deepest
    qualifying pinch wins."""
    import numpy as np
    px = int(full.sum())
    widths = full.sum(axis=1)
    rows_with = np.nonzero(widths)[0]
    if not px or not len(rows_with):
        return None
    top, bottom = int(rows_with[0]), int(rows_with[-1]) + 1
    min_mass = max(200, SEAM_MIN_MASS_FRAC * px)
    min_height = max(10, 0.3 * face_h)
    best = None
    for start in range(max(top + 1, int(min_seam_row)), bottom):
        for stop in range(start + 1,
                          min(bottom, start + SEAM_MAX_ROWS) + 1):
            pinch = widths[start:stop]
            if not pinch.all():
                continue
            above_ref = int(widths[max(top, start
                                        - SEAM_REF_ROWS):start]
                            .max(initial=0))
            below_ref = int(widths[stop:stop + SEAM_REF_ROWS]
                            .max(initial=0))
            ref = min(above_ref, below_ref)
            if ref < 20 or int(pinch.max()) \
                    > SEAM_MAX_WIDTH_FRAC * ref:
                continue
            above = full.copy()
            above[start:] = False
            below = full.copy()
            below[:start] = False
            above_px, below_px = int(above.sum()), \
                int(below.sum())
            if above_px < min_mass or below_px < min_mass \
                    or start - top < min_height \
                    or bottom - start < min_height:
                continue
            if _components(above)[0][0] < 0.8 * above_px \
                    or _components(below)[0][0] \
                    < 0.8 * below_px:
                continue
            ratio = float(pinch.max()) / ref
            cand = {"rows": (int(start), int(stop)),
                    "above": above, "below": below,
                    "pinch_width": int(pinch.max()),
                    "ref_width": ref}
            # Deepest pinch wins; ties take the longer run
            # so the record names the whole hem gap.
            if best is None or ratio < best[0] or (
                    ratio == best[0]
                    and stop - start
                    > best[1]["rows"][1] - best[1]["rows"][0]):
                best = (ratio, cand)
    return best[1] if best else None


def _cut_parts(cluster):
    """Cut-part records of a judged cluster (cycle 5363: a
    bridge-split cluster carries two; older/single cuts one
    synthesised from the cluster fields)."""
    parts = cluster.get("cut_parts")
    if parts:
        return parts
    return [{"base": cluster["cut_base"],
             "side": None, "px": cluster["px"],
             "bbox": cluster["bbox"],
             "cut_file": cluster["cut_file"]}]


def carve_foreign(result_dir, out_dir):
    """Run the B7 prototype; write composite/cleaned/rehomed
    PNGs + report.json under ``out_dir``, return the report."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    report = {"dir": result_dir, "out": out_dir, "problems": [],
              "views": [], "excluded": {"inpainted": 0, "scene": 0}}
    os.makedirs(os.path.join(out_dir, "cleaned"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "rehomed"), exist_ok=True)
    manifest, problem = _load_manifest(result_dir)
    if problem:
        report["problems"].append(problem)
        _write_report(report, out_dir)
        return report
    if not isinstance(manifest, dict):
        report["problems"].append(
            f"manifest.json is not a JSON object (got "
            f"{type(manifest).__name__}); nothing carved -- "
            "re-split, or restore the original manifest")
        _write_report(report, out_dir)
        return report
    layers = manifest.get("layers")
    if not isinstance(layers, list):
        report["problems"].append(
            "manifest.json layers is not a list of layer objects; "
            "nothing carved -- re-split, or restore the "
            "original manifest")
        _write_report(report, out_dir)
        return report
    canvas = _canvas_size(manifest)
    if canvas is None and layers:
        report["problems"].append(
            "manifest.json canvas is missing or unusable; plate "
            "size is judged against each view's most common "
            "plate size instead of the recorded canvas")

    # Shape-validate and inspect plates before carving any of
    # them (cycle 5202, mirror of debris 5196): a string layer
    # or an int name crashed on .get()/strip, a nameless layer
    # was carried as "?", an alpha-less donor/receiver
    # converted to a full-canvas opaque slab, and a thumbnail
    # listed first set the view shape so the healthy layers
    # were the ones dropped.  Unusable plates are named and
    # are neither donors nor receivers; the healthy donor
    # still carves.
    candidates = []       # usable plates, before the size check
    for layer in layers:
        if not isinstance(layer, dict):
            report["problems"].append(
                f"layer entry {layer!r} is not an object; "
                "skipped, not carved")
            continue
        name = layer.get("name")
        if not isinstance(name, str) or not name.strip():
            report["problems"].append(
                f"layer with unusable name {name!r} skipped, "
                "not carved")
            continue
        parsed = parse_layer_name(name)
        # Only a known base's twin is a routine excluded
        # completion (cycle 5269): an unknown _inpainted twin
        # is a combined/lookalike layer and is named below on
        # its usable plate, not silently counted away here.
        # A joined twin is named below too (cycle 5288), not
        # counted as a routine completion.
        if parsed["inpainted"] and parsed["base"] is not None \
                and not _joined_problem(name, layer):
            report["excluded"]["inpainted"] += 1
            continue
        if parsed["base"] in SCENE_BASES:
            report["excluded"]["scene"] += 1
            continue
        fname = layer.get("file")
        if not isinstance(fname, str) or not fname.strip():
            report["problems"].append(
                f"{name}: unusable file {fname!r}; skipped, "
                "not carved")
            continue
        path = os.path.join(result_dir, fname)
        if not os.path.isfile(path):
            report["problems"].append(
                f"{name}: file {fname!r} is missing or not a "
                "regular file; skipped, not carved")
            continue
        try:
            with Image.open(path) as img:
                has_alpha = img.mode in ("RGBA", "LA", "PA") or \
                    "transparency" in img.info
                mode, size = img.mode, img.size
                img.load()   # header alone passes a truncated PNG
                rgba = np.array(img.convert("RGBA"))
        except Exception as e:                     # noqa: BLE001
            report["problems"].append(f"{name}: unreadable ({e})")
            continue
        if not has_alpha:
            report["problems"].append(
                f"{name}: file {fname!r} has no alpha channel "
                f"(mode {mode}); a flattened plate is an opaque "
                "slab, not a cut-out section -- skipped, not a "
                "donor and not a receiver")
            continue
        candidates.append({
            "name": name, "parsed": parsed, "layer": layer,
            "file": fname, "rgba": rgba, "size": size,
        })

    # Size check per view: the recorded canvas when usable,
    # else the view's modal plate size -- never simply the
    # first plate, or a thumbnail listed first makes the
    # healthy layers the ones that get skipped (cycle 5202).
    # A duplicate name keeps the first usable plate: two
    # "footwear-l" layers double-judged the donor and
    # double-counted the receiver (cycle 5202).
    expected_by_view = {}
    for cand in candidates:
        view = cand["parsed"]["view"]
        if view in expected_by_view:
            continue
        if canvas is not None:
            expected_by_view[view] = canvas
        else:
            counts = {}
            for other in candidates:
                if other["parsed"]["view"] == view:
                    counts[other["size"]] = \
                        counts.get(other["size"], 0) + 1
            expected_by_view[view] = max(
                counts, key=lambda s: (counts[s], s[0] * s[1]))
    entries = []
    seen_names = set()
    for cand in candidates:
        expected = expected_by_view[cand["parsed"]["view"]]
        if cand["size"] != expected:
            report["problems"].append(
                f"{cand['name']}: file {cand['file']!r} is "
                f"{cand['size'][0]}x{cand['size'][1]}, not the "
                f"{expected[0]}x{expected[1]} "
                f"{'canvas' if canvas is not None else 'view plate size'}; "
                "layers are full-canvas plates -- skipped, not "
                "carved in thumbnail coordinates, not a donor "
                "and not a receiver")
            continue
        if cand["name"] in seen_names:
            report["problems"].append(
                f"{cand['name']}: duplicate layer name; keeping "
                "the first usable plate, this one skipped so it "
                "cannot double-judge the donor or double-count "
                "a receiver")
            continue
        seen_names.add(cand["name"])
        # An unknown layer is named, never silently dropped
        # (cycle 5269, mirroring eye-stack 5268): checked on
        # the usable plate only, so an unusable unknown plate
        # is named for its plate above and not twice, and a
        # duplicate reaches the duplicate naming above instead
        # of a second unknown line.  It joins no view: it
        # parses viewless with no family, so as an entry it
        # invented an empty single view beside the sheet's
        # real views, and it is never a donor or receiver.
        if cand["parsed"]["base"] is None:
            report["problems"].append(
                _unknown_problem(cand["name"]))
        # A join under a known name is named beside the
        # unknown test (cycle 5288): "footwear-l"
        # combined_from footwear-l+leg-l carved as a clean
        # donor and a kind-combined "back hair" received
        # 1,000px, all with problems [].  The record that
        # supplied the usable plate decides, so an unusable
        # joined plate is named only for its plate and a
        # skipped duplicate join only as a duplicate.  A
        # joined layer joins no view and is never a donor
        # or receiver.
        joined = _joined_problem(cand["name"], cand["layer"])
        if joined:
            report["problems"].append(joined)
        if cand["parsed"]["base"] is None or joined:
            continue
        rgba = cand["rgba"]
        claimed = rgba[..., 3] > CLAIM_ALPHA
        comps = _components(claimed)
        main_mask = np.zeros(claimed.shape, bool)
        if comps:
            main_mask[comps[0][1]] = comps[0][2]
        ys, xs = np.nonzero(claimed)
        entries.append({
            **cand, "claimed": claimed, "comps": comps,
            "bbox": ([int(xs.min()), int(ys.min()),
                      int(xs.max()) + 1, int(ys.max()) + 1]
                     if len(xs) else None),
            "claimed_px": int(claimed.sum()),
            "median": _median_colour(rgba, main_mask),
            "family": _family(cand["parsed"]["base"]),
        })

    views = {}
    for e in entries:
        views.setdefault(e["parsed"]["view"], []).append(e)
    cleaned_used = set()

    for view, ventries in views.items():
        shape = ventries[0]["rgba"].shape[:2]
        composite = np.zeros(shape + (4,), np.uint8)
        composite[..., :3] = 24
        composite[..., 3] = 255
        donor_rows, receivers = [], {}
        rehome_imgs = {}
        cut_imgs = {}   # cut_file -> RGBA plate (cycle 5362)
        trim_imgs = {}  # trim_file -> plate (cycle 5370)
        face_entry = next(
            (o for o in ventries
             if o["parsed"]["base"] == "face"
             and o["bbox"] is not None), None)

        for e in ventries:
            if e["parsed"]["base"] not in DONOR_BASES:
                continue
            if e["rgba"].shape[:2] != shape:
                report["problems"].append(
                    f"{e['name']}: canvas shape differs from view, "
                    "skipped")
                continue
            claimed, rgba = e["claimed"], e["rgba"]
            claimed_px = e["claimed_px"]
            row = {"name": e["name"], "claimed_px": claimed_px,
                   "components_before": len(e["comps"]),
                   "main_share_before": round(
                       e["comps"][0][0] / claimed_px, 4)
                   if claimed_px and e["comps"] else None,
                   "clusters": []}
            if not claimed_px or e["median"] is None:
                row.update(empty=True, verdict="no-foreign-cluster",
                           kept_own_px=0, carved_px=0, cut_px=0,
                           foreign_unresolved_px=0,
                           accounting_ok=True)
                donor_rows.append(row)
                continue

            ys, xs = np.nonzero(claimed)
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            crop_claim = claimed[y0:y1, x0:x1]
            rgb = rgba[y0:y1, x0:x1, :3].astype(np.float32)
            # Donor own colour: median of the largest
            # component, unless that mass is a fused garment
            # on a skin-kind donor (cycle 5361, see
            # SKIN_ANCHOR_BASES) -- then the face skin anchor
            # is own and the garment is foreign.
            prototype = e["median"]
            row["donor_prototype"] = "median"
            if e["parsed"]["base"] in SKIN_ANCHOR_BASES:
                anchor = next(
                    (o["median"] for o in ventries
                     if o["parsed"]["base"] == "face"
                     and o["median"] is not None), None)
                if anchor is not None and float(np.sqrt(
                        ((prototype - anchor) ** 2).sum())) \
                        > FAR_FROM_DONOR:
                    anchor_dist = np.sqrt(
                        ((rgb - anchor) ** 2).sum(axis=2))
                    skin_px = int((crop_claim
                                   & (anchor_dist
                                      <= NEAR_RECEIVER)).sum())
                    if skin_px >= CLUSTER_MIN_PX and \
                            skin_px >= SKIN_ANCHOR_MIN_SHARE \
                            * claimed_px:
                        prototype = anchor
                        row["donor_prototype"] = "skin-anchor"
                        row["skin_anchor_px"] = skin_px
            donor_dist = np.sqrt(
                ((rgb - prototype) ** 2).sum(axis=2))
            lum = rgb @ np.array([0.299, 0.587, 0.114],
                                 dtype=np.float32)
            line_art = crop_claim & (lum <= LINE_ART_LUM)
            far = crop_claim & ~line_art & (donor_dist > FAR_FROM_DONOR)

            # Best receiver per px (different family, never the
            # hair base, receiver must claim >= cluster px --
            # checked per cluster below).
            best_dist = np.full(crop_claim.shape, np.inf,
                                dtype=np.float32)
            candidates = []
            for o in ventries:
                if o is e or o["family"] is None \
                        or o["family"] == e["family"] \
                        or o["parsed"]["base"] == "hair base" \
                        or o["parsed"]["base"] in FEATURE_BASES \
                        or o["median"] is None \
                        or o["rgba"].shape[:2] != shape:
                    continue
                candidates.append(o)
                d = np.sqrt(((rgb - o["median"]) ** 2).sum(axis=2))
                if e["parsed"]["side"] and \
                        o["parsed"]["side"] == e["parsed"]["side"]:
                    d = d - SIDE_BIAS
                best_dist = np.minimum(best_dist, d)

            cand = far & (best_dist <= NEAR_RECEIVER) & \
                (best_dist + MARGIN < donor_dist)
            carved = np.zeros(crop_claim.shape, bool)
            unresolved = np.zeros(crop_claim.shape, bool)

            # Receiver choice is per CLUSTER, colour + geometry:
            # colour alone named footwear-l for dark topwear
            # mass 400px from any boot (dark hair, dark boots
            # and line art share medians), and strict touching
            # named nothing (embedded clusters are ringed by
            # donor px; stored border hits were 0 everywhere).
            # A receiver must colour-match the cluster median
            # AND lie within MAX_RECEIVER_GAP px of it; score
            # = colour dist + 2*gap - same-side bias.
            for px, sl, ccrop in _components(cand):
                bbox = [int(sl[1].start) + x0,
                        int(sl[0].start) + y0,
                        int(sl[1].stop) + x0,
                        int(sl[0].stop) + y0]
                full = np.zeros(crop_claim.shape, bool)
                full[sl] = ccrop
                max_edt = float(
                    ndimage.distance_transform_edt(full).max()) \
                    if px else 0.0
                colour = _median_colour(
                    rgba[y0:y1, x0:x1], full)
                donor_cd = float(np.sqrt(
                    ((colour - prototype) ** 2).sum()))
                o, o_cd, o_gap, o_score = None, None, None, None
                excluded_below_chin = None
                for cand_o in candidates:
                    cd = float(np.sqrt(
                        ((colour - cand_o["median"]) ** 2)
                        .sum()))
                    if cd > NEAR_RECEIVER \
                            or cd + MARGIN >= donor_cd:
                        continue
                    if cand_o["parsed"]["base"] \
                            in HEAD_RECEIVER_BASES \
                            and cand_o["bbox"] is not None:
                        rows = np.nonzero(full)[0] + y0
                        if len(rows) and float(
                                (rows >= cand_o["bbox"][3])
                                .mean()) > 0.5:
                            excluded_below_chin = \
                                cand_o["name"]
                            continue
                    if "edt" not in cand_o:
                        cand_o["edt"] = \
                            ndimage.distance_transform_edt(
                                ~cand_o["claimed"]
                            ).astype(np.float32)
                    gap = float(cand_o["edt"][y0:y1, x0:x1]
                                [full].min())
                    score = cd + 2.0 * gap
                    if e["parsed"]["side"] and \
                            cand_o["parsed"]["side"] == \
                            e["parsed"]["side"]:
                        score -= SIDE_BIAS
                    if o_score is None or score < o_score:
                        o, o_cd, o_gap, o_score = \
                            cand_o, cd, gap, score
                rec = {"receiver": o["name"] if o else None,
                       "px": px, "bbox": bbox,
                       "colour_dist_receiver":
                           round(o_cd, 1) if o else None,
                       "colour_dist_donor": round(donor_cd, 1),
                       "max_thickness_px": round(max_edt, 2),
                       "receiver_gap_px":
                           round(o_gap, 1) if o else None}
                if excluded_below_chin:
                    rec["receiver_excluded_below_chin"] = \
                        excluded_below_chin
                if px < CLUSTER_MIN_PX:
                    rec["disposition"] = "unresolved-small"
                    unresolved |= full
                elif max_edt <= THIN_MAX_EDT:
                    rec["disposition"] = "unresolved-thin"
                    unresolved |= full
                elif o is None or o_gap > MAX_RECEIVER_GAP:
                    rec["disposition"] = (
                        "unresolved-skin-below-chin"
                        if o is None and excluded_below_chin
                        else "unresolved-no-near-receiver")
                    unresolved |= full
                elif o["claimed_px"] < px:
                    # Receiver smaller than the cluster is a
                    # colour coincidence, not a home (B1) --
                    # unless the donor is skin-anchor (its
                    # main mass is a fused garment, 5361) and
                    # the cluster is garment-coloured with
                    # garment-family border contact: then it
                    # is cut to its own garment piece (5362)
                    # rather than staying labelled leg/arm.
                    cut = None
                    if row.get("donor_prototype") == \
                            "skin-anchor" \
                            and px >= CUT_MIN_PX \
                            and o["parsed"]["base"] in \
                            CUT_RECEIVER_BASES \
                            and face_entry is not None:
                        # Full-canvas dilation: contact above
                        # the donor bbox edge is still contact
                        # (a crop-clipped ring misses it).
                        canvas_mask = np.zeros(shape, bool)
                        canvas_mask[y0:y1, x0:x1] = full
                        dil = ndimage.binary_dilation(
                            canvas_mask,
                            structure=np.ones((3, 3))) \
                            & ~canvas_mask
                        contact = {}
                        for other in ventries:
                            if other is e or other["family"] \
                                    not in GARMENT_FAMILIES:
                                continue
                            c = int((dil
                                     & other["claimed"]).sum())
                            if c:
                                contact[other["name"]] = c
                        if contact and max(contact.values()) \
                                >= CUT_MIN_CONTACT:
                            chin = face_entry["bbox"][3]
                            face_h = chin - \
                                face_entry["bbox"][1]
                            base = "topwear" if bbox[1] \
                                < chin + 0.5 * face_h \
                                else "bottomwear"
                            cut = (base, contact)
                    if cut is None:
                        rec["disposition"] = \
                            "unresolved-receiver-too-small"
                        unresolved |= full
                    else:
                        rec["disposition"] = "cut-own-piece"
                        rec["cut_base"] = cut[0]
                        rec["cut_contact"] = cut[1]
                        # Bridge split (cycle 5363): a leg
                        # donor's skirt-to-sock outline bridge
                        # over visible skin means the lower
                        # mass is its own hosiery section; the
                        # bridge strokes stay in the donor.
                        bridge = None
                        if e["parsed"]["base"] == "leg":
                            skin_mask = crop_claim & ~full & \
                                (donor_dist <= NEAR_RECEIVER)
                            bridge = _bridge_split(full, skin_mask)
                        if bridge is None:
                            part_specs = [(cut[0], None, full)]
                        else:
                            part_specs = [
                                (cut[0], None, bridge["above"]),
                                ("hosiery",
                                 e["parsed"]["side"],
                                 bridge["below"])]
                            unresolved |= bridge["bridge"]
                            rec["cut_bridge_px"] = int(
                                bridge["bridge"].sum())
                            rec["cut_bridge_rows"] = [
                                bridge["rows"][0] + y0,
                                bridge["rows"][1] + y0]
                            rec["cut_bridge_skin_px"] = \
                                bridge["skin_px"]
                        # Hem-seam split (cycle 5364): a
                        # topwear cut mass (the bridge-split
                        # upper mass, or the whole cluster)
                        # pinched at the jacket hem between
                        # two wide masses is jacket + skirt;
                        # the skirt becomes its own bottomwear
                        # piece instead of riding the topwear.
                        if cut[0] == "topwear":
                            seam = _seam_split(
                                part_specs[0][2],
                                chin + 0.5 * face_h - y0,
                                face_h)
                            if seam is not None:
                                part_specs = [
                                    ("topwear", None,
                                     seam["above"]),
                                    ("bottomwear", None,
                                     seam["below"]),
                                ] + part_specs[1:]
                                rec["cut_seam_rows"] = [
                                    seam["rows"][0] + y0,
                                    seam["rows"][1] + y0]
                                rec["cut_seam_pinch_width"] = \
                                    seam["pinch_width"]
                                rec["cut_seam_ref_width"] = \
                                    seam["ref_width"]
                        rec["cut_parts"] = []
                        for part_base, part_side, part_mask \
                                in part_specs:
                            part_px = int(part_mask.sum())
                            pys, pxs = np.nonzero(part_mask)
                            fname = (
                                f"{_safe(e['name'])}_cut"
                                f"{len(cut_imgs) + 1}.png")
                            rec["cut_parts"].append({
                                "base": part_base,
                                "side": part_side,
                                "px": part_px,
                                "bbox": [
                                    int(pxs.min()) + x0,
                                    int(pys.min()) + y0,
                                    int(pxs.max()) + 1 + x0,
                                    int(pys.max()) + 1 + y0],
                                "cut_file": fname})
                            carved |= part_mask
                            img = np.zeros(shape + (4,), np.uint8)
                            img[y0:y1, x0:x1][part_mask] = \
                                rgba[y0:y1, x0:x1][part_mask]
                            cut_imgs[fname] = img
                        rec["cut_file"] = \
                            rec["cut_parts"][0]["cut_file"]
                        rec["cut_px"] = sum(
                            part["px"]
                            for part in rec["cut_parts"])
                else:
                    rec["disposition"] = "carved-rehome"
                    carved |= full
                    img = rehome_imgs.setdefault(
                        o["name"],
                        np.zeros(shape + (4,), np.uint8))
                    img[y0:y1, x0:x1][full] = \
                        rgba[y0:y1, x0:x1][full]
                    agg = receivers.setdefault(o["name"], {
                        "receiver": o["name"], "px": 0,
                        "donors": {}})
                    agg["px"] += px
                    agg["donors"][e["name"]] = \
                        agg["donors"].get(e["name"], 0) + px
                if px >= CLUSTER_MIN_PX:
                    row["clusters"].append(rec)

            # Far px no receiver matched: shading/detail
            # kept, large clusters named foreign-unresolved
            # -- unless the cluster is accent trim fused
            # with skin (cycle 5370): saturated, below the
            # chin, far from skin/hair medians, touching
            # one garment-family section dominantly with
            # zero overlap.  The bow belongs to the jacket
            # it borders, not the leg it is fused into.
            unmatched = far & ~cand
            for px, sl, ccrop in _components(unmatched):
                if px < CLUSTER_MIN_PX:
                    continue
                full = np.zeros(crop_claim.shape, bool)
                full[sl] = ccrop
                bbox = [int(sl[1].start) + x0,
                        int(sl[0].start) + y0,
                        int(sl[1].stop) + x0,
                        int(sl[0].stop) + y0]
                trim = None
                trim_candidate = False
                if e["parsed"]["base"] in SKIN_ANCHOR_BASES \
                        and face_entry is not None:
                    colour = _median_colour(
                        rgba[y0:y1, x0:x1], full)
                    rows = np.nonzero(full)[0] + y0
                    max_edt = float(ndimage
                        .distance_transform_edt(full).max())
                    if colour is not None \
                            and max_edt > THIN_MAX_EDT \
                            and float(colour.max()
                                      - colour.min()) \
                                >= TRIM_MIN_SATURATION \
                            and float(np.sqrt(
                                ((colour - prototype) ** 2)
                                .sum())) > FAR_FROM_DONOR \
                            and len(rows) and float(
                                (rows >= face_entry["bbox"][3])
                                .mean()) > 0.5 \
                            and all(
                                float(np.sqrt(
                                    ((colour - o["median"])
                                     ** 2).sum()))
                                > NEAR_RECEIVER
                                for o in ventries
                                if o["family"] == "hair"
                                and o["median"] is not None):
                        canvas_mask = np.zeros(shape, bool)
                        canvas_mask[y0:y1, x0:x1] = full
                        dil = ndimage.binary_dilation(
                            canvas_mask,
                            structure=np.ones((3, 3))) \
                            & ~canvas_mask
                        touches = {}
                        for other in ventries:
                            if other is e or other["family"] \
                                    not in GARMENT_FAMILIES \
                                    or other["claimed_px"] \
                                        <= px \
                                    or (canvas_mask
                                        & other["claimed"]).any():
                                continue
                            c = int((dil
                                     & other["claimed"]).sum())
                            if c:
                                touches[other["name"]] = \
                                    (c, other)
                        total_touch = sum(
                            c for c, _o in touches.values())
                        if touches:
                            touch_px, target = max(
                                touches.values(),
                                key=lambda t: t[0])
                            if touch_px \
                                    >= TRIM_MIN_TOUCH_PX \
                                    and touch_px \
                                    >= TRIM_MIN_TOUCH_SHARE \
                                    * total_touch:
                                trim = (target, colour,
                                        touch_px, max_edt)
                        if trim is None and total_touch \
                                < TRIM_MIN_TOUCH_PX:
                            # No existing garment section
                            # borders the trim -- in John's
                            # fresh split the jacket torso
                            # the bow borders is still
                            # inside this donor.  Record a
                            # candidate: apply joins it to
                            # a section cut/reunified in
                            # the same apply if it borders
                            # one dominantly (leftover
                            # precedent, cycle 5369).
                            trim_candidate = True
                if trim is None:
                    unresolved |= full
                    rec = {"receiver": None, "px": px,
                           "bbox": bbox,
                           "disposition":
                               "foreign-unresolved"}
                    if trim_candidate:
                        fname = (
                            f"{_safe(e['name'])}_trim"
                            f"{len(trim_imgs) + 1}.png")
                        img = np.zeros(shape + (4,),
                                       np.uint8)
                        img[y0:y1, x0:x1][full] = \
                            rgba[y0:y1, x0:x1][full]
                        trim_imgs[fname] = img
                        rec["trim_candidate"] = True
                        rec["trim_file"] = fname
                    row["clusters"].append(rec)
                else:
                    target, colour, touch_px, max_edt = trim
                    carved |= full
                    img = rehome_imgs.setdefault(
                        target["name"],
                        np.zeros(shape + (4,), np.uint8))
                    img[y0:y1, x0:x1][full] = \
                        rgba[y0:y1, x0:x1][full]
                    agg = receivers.setdefault(
                        target["name"], {
                            "receiver": target["name"],
                            "px": 0, "donors": {}})
                    agg["px"] += px
                    agg["donors"][e["name"]] = \
                        agg["donors"].get(e["name"], 0) + px
                    row["clusters"].append({
                        "receiver": target["name"],
                        "px": px, "bbox": bbox,
                        "disposition": "carved-rehome",
                        "colour_dist_receiver": round(
                            float(np.sqrt(
                                ((colour
                                  - target["median"]) ** 2)
                                .sum())), 1),
                        "colour_dist_donor": round(
                            float(np.sqrt(
                                ((colour - prototype) ** 2)
                                .sum())), 1),
                        "max_thickness_px":
                            round(max_edt, 2),
                        "receiver_gap_px": 0.0,
                        "trim_rehome": True,
                        "trim_touch_px": touch_px})

            # Neutral cuff trim fused with skin (cycle
            # 5373): cuff white/grey sits inside the
            # far-from-donor line, so it never reaches the
            # unmatched loop above.  Judge it by colour
            # directly: neutral-to-blue light cluster in a
            # skin-kind donor below the chin, far from
            # hair medians, touching one garment-family
            # section dominantly with zero overlap.
            row["cuff_px"] = 0
            if e["parsed"]["base"] in SKIN_ANCHOR_BASES \
                    and face_entry is not None:
                _spread = rgb.max(axis=2) - rgb.min(axis=2)
                _cuff_mask = crop_claim & ~carved \
                    & ~unresolved \
                    & (_spread <= CUFF_MAX_SPREAD) \
                    & (rgb.min(axis=2) >= CUFF_MIN_CHANNEL) \
                    & (rgb[:, :, 2] >= rgb[:, :, 0]
                       - CUFF_MAX_RED_BIAS)
                for px, sl, ccrop in _components(_cuff_mask):
                    if px < CLUSTER_MIN_PX:
                        continue
                    full = np.zeros(crop_claim.shape, bool)
                    full[sl] = ccrop
                    colour = _median_colour(
                        rgba[y0:y1, x0:x1], full)
                    rows = np.nonzero(full)[0] + y0
                    if colour is None or not len(rows) \
                            or float((rows
                                      >= face_entry["bbox"][3])
                                     .mean()) <= 0.5 \
                            or any(
                                float(np.sqrt(
                                    ((colour - o["median"])
                                     ** 2).sum()))
                                <= NEAR_RECEIVER
                                for o in ventries
                                if o["family"] == "hair"
                                and o["median"] is not None):
                        continue
                    canvas_mask = np.zeros(shape, bool)
                    canvas_mask[y0:y1, x0:x1] = full
                    dil = ndimage.binary_dilation(
                        canvas_mask,
                        structure=np.ones((3, 3))) \
                        & ~canvas_mask
                    touches = {}
                    for other in ventries:
                        if other is e or other["family"] \
                                not in GARMENT_FAMILIES \
                                or other["claimed_px"] <= px \
                                or (canvas_mask
                                    & other["claimed"]).any():
                            continue
                        c = int((dil
                                 & other["claimed"]).sum())
                        if c:
                            touches[other["name"]] = (c, other)
                    if not touches:
                        continue
                    total_touch = sum(
                        c for c, _o in touches.values())
                    touch_px, target = max(
                        touches.values(), key=lambda t: t[0])
                    if touch_px < CUFF_MIN_TOUCH_PX \
                            or touch_px < CUFF_MIN_TOUCH_SHARE \
                            * total_touch:
                        continue
                    carved |= full
                    row["cuff_px"] += px
                    img = rehome_imgs.setdefault(
                        target["name"],
                        np.zeros(shape + (4,), np.uint8))
                    img[y0:y1, x0:x1][full] = \
                        rgba[y0:y1, x0:x1][full]
                    agg = receivers.setdefault(
                        target["name"], {
                            "receiver": target["name"],
                            "px": 0, "donors": {}})
                    agg["px"] += px
                    agg["donors"][e["name"]] = \
                        agg["donors"].get(e["name"], 0) + px
                    row["clusters"].append({
                        "receiver": target["name"],
                        "px": px,
                        "bbox": [int(sl[1].start) + x0,
                                 int(sl[0].start) + y0,
                                 int(sl[1].stop) + x0,
                                 int(sl[0].stop) + y0],
                        "disposition": "carved-rehome",
                        "colour_dist_receiver": round(
                            float(np.sqrt(
                                ((colour
                                  - target["median"]) ** 2)
                                .sum())), 1),
                        "colour_dist_donor": round(
                            float(np.sqrt(
                                ((colour - prototype) ** 2)
                                .sum())), 1),
                        "max_thickness_px": round(
                            float(ndimage
                                .distance_transform_edt(full)
                                .max()), 2),
                        "receiver_gap_px": 0.0,
                        "cuff_rehome": True,
                        "cuff_touch_px": touch_px})

            # Hair-debris garment donor (cycle 5371): the
            # donor prototype itself is the hair colour, so
            # the strand fragments never read foreign.  A
            # fragmented garment-family donor matching a
            # larger hair section and far from every
            # same-family garment section is debris; its
            # hair-coloured components touching one hair
            # section dominantly join that section.
            row["hair_debris_px"] = 0
            # Overall median, not the largest-component
            # prototype (cycle 5375): once the big strand
            # has moved, the largest remainder component
            # can be a shadow speck while the donor as a
            # whole is still exact hair colour.
            debris_colour = _median_colour(rgba, claimed)
            if debris_colour is None:
                debris_colour = prototype
            if e["family"] in GARMENT_FAMILIES \
                    and len(e["comps"]) >= 2 \
                    and row["main_share_before"] is not None \
                    and row["main_share_before"] \
                        < HAIR_DEBRIS_MAX_MAIN_SHARE:
                same_family = [
                    o for o in ventries
                    if o is not e
                    and o["family"] == e["family"]
                    and o["median"] is not None
                    and o["rgba"].shape[:2] == shape]
                hair_sections = [
                    o for o in ventries
                    if o["family"] == "hair"
                    and o["parsed"]["base"] != "hair base"
                    and o["median"] is not None
                    and o["rgba"].shape[:2] == shape
                    and o["claimed_px"] > claimed_px
                    and float(np.sqrt(
                        ((debris_colour - o["median"])
                         ** 2).sum()))
                        <= HAIR_DEBRIS_MAX_COLOUR_DIST]
                if same_family and hair_sections \
                        and max(o["claimed_px"]
                                for o in same_family) \
                            > claimed_px \
                        and all(
                            float(np.sqrt(
                                ((debris_colour
                                  - o["median"]) ** 2)
                                 .sum()))
                            > FAR_FROM_DONOR
                            for o in same_family):
                    for comp_px, sl, ccrop in e["comps"]:
                        if comp_px \
                                < HAIR_DEBRIS_SPECK_MIN_PX:
                            continue
                        speck = comp_px \
                            <= HAIR_DEBRIS_SPECK_MAX_PX
                        # Component slices are full-canvas;
                        # shift into donor-crop coords.
                        full = np.zeros(crop_claim.shape,
                                        bool)
                        full[sl[0].start - y0:
                             sl[0].stop - y0,
                             sl[1].start - x0:
                             sl[1].stop - x0] = ccrop
                        move = full & ~carved
                        move_px = int(move.sum())
                        if move_px \
                                < HAIR_DEBRIS_SPECK_MIN_PX \
                                or move_px < 0.5 * comp_px:
                            continue
                        colour = _median_colour(
                            rgba[y0:y1, x0:x1], full)
                        # A speck whose median is the
                        # garment colour itself stays; a
                        # dark outline speck sits nearer
                        # the garment median than a strand
                        # does, so the speck line is the
                        # hair-colour distance, not FAR.
                        garment_line = \
                            HAIR_DEBRIS_MAX_COLOUR_DIST \
                            if speck else FAR_FROM_DONOR
                        if colour is None or any(
                                float(np.sqrt(
                                    ((colour - o["median"])
                                     ** 2).sum()))
                                <= garment_line
                                for o in same_family):
                            continue
                        canvas_mask = np.zeros(shape, bool)
                        canvas_mask[y0:y1, x0:x1] = full
                        dil = ndimage.binary_dilation(
                            canvas_mask,
                            structure=np.ones((3, 3))) \
                            & ~canvas_mask
                        comp_rgb = rgba[:, :, :3][
                            canvas_mask].astype(np.float32)
                        touches = {}
                        tip = None
                        for o in hair_sections:
                            dists = np.sqrt(
                                ((comp_rgb - o["median"])
                                 ** 2).sum(axis=1))
                            hair_share = float(
                                (dists
                                 <= HAIR_DEBRIS_MAX_COLOUR_DIST
                                 ).mean()) if len(dists) \
                                else 0.0
                            median_ok = float(np.sqrt(
                                ((colour - o["median"])
                                 ** 2).sum())) \
                                <= HAIR_DEBRIS_MAX_COLOUR_DIST
                            outline_ok = speck and float(
                                colour.max()) \
                                <= HAIR_DEBRIS_OUTLINE_MAX_CHANNEL
                            if not (median_ok or outline_ok
                                    or (speck and hair_share
                                        >= HAIR_DEBRIS_SPECK_HAIR_SHARE)):
                                continue
                            c = int((dil & o["claimed"]).sum()) \
                                + int((canvas_mask
                                       & o["claimed"]).sum())
                            if c:
                                touches[o["name"]] = (
                                    c, o, outline_ok
                                    and not median_ok
                                    and hair_share
                                    < HAIR_DEBRIS_SPECK_HAIR_SHARE)
                            elif speck and hair_share \
                                    >= HAIR_DEBRIS_TIP_SHARE:
                                gap = float(ndimage
                                    .distance_transform_edt(
                                        ~o["claimed"])[
                                            canvas_mask].min())
                                if gap \
                                        <= HAIR_DEBRIS_TIP_MAX_GAP \
                                        and (tip is None
                                             or gap < tip[0]):
                                    tip = (gap, o)
                        gap_px = 0.0
                        if touches:
                            total_touch = sum(
                                c for c, _o, _ol
                                in touches.values())
                            touch_px, target, outline_only \
                                = max(touches.values(),
                                      key=lambda t: t[0])
                            if touch_px \
                                    < HAIR_DEBRIS_MIN_TOUCH_PX \
                                    or touch_px \
                                    < HAIR_DEBRIS_MIN_TOUCH_SHARE \
                                    * total_touch:
                                continue
                            if outline_only and any(
                                    o is not e
                                    and o["family"] != "hair"
                                    and o["rgba"].shape[:2]
                                        == shape
                                    and ((dil & o["claimed"])
                                         .any()
                                         or (canvas_mask
                                             & o["claimed"])
                                         .any())
                                    for o in ventries):
                                # Outline touching a
                                # garment/skin section is
                                # as much theirs as the
                                # hair's; it stays.
                                continue
                        elif tip is not None:
                            gap_px, target = tip
                            touch_px = 0
                        else:
                            continue
                        carved |= move
                        row["hair_debris_px"] += move_px
                        img = rehome_imgs.setdefault(
                            target["name"],
                            np.zeros(shape + (4,),
                                     np.uint8))
                        img[y0:y1, x0:x1][move] = \
                            rgba[y0:y1, x0:x1][move]
                        agg = receivers.setdefault(
                            target["name"], {
                                "receiver": target["name"],
                                "px": 0, "donors": {}})
                        agg["px"] += move_px
                        agg["donors"][e["name"]] = \
                            agg["donors"].get(
                                e["name"], 0) + move_px
                        ys_c, xs_c = np.nonzero(full)
                        row["clusters"].append({
                            "receiver": target["name"],
                            "px": move_px,
                            "bbox": [
                                int(xs_c.min()) + x0,
                                int(ys_c.min()) + y0,
                                int(xs_c.max()) + 1 + x0,
                                int(ys_c.max()) + 1 + y0],
                            "disposition": "carved-rehome",
                            "colour_dist_receiver": round(
                                float(np.sqrt(
                                    ((colour
                                      - target["median"])
                                     ** 2).sum())), 1),
                            "colour_dist_donor": round(
                                float(np.sqrt(
                                    ((colour - prototype)
                                     ** 2).sum())), 1),
                            "max_thickness_px": round(
                                float(ndimage
                                    .distance_transform_edt(
                                        full).max()), 2),
                            "receiver_gap_px": round(
                                gap_px, 1),
                            "hair_debris_rehome": True,
                            "hair_debris_touch_px":
                                touch_px,
                            "hair_debris_gap_px": round(
                                gap_px, 1)})

            # Garment column rehome (cycle 5374): a
            # garment piece section carrying another
            # garment's panel as a narrow top column
            # above a widening row (John's jacket front
            # panel fused to the skirt piece).  The
            # column joins the other-family garment
            # section it touches dominantly.
            row["column_px"] = 0
            if e["family"] in GARMENT_FAMILIES \
                    and e["parsed"]["piece"] is not None:
                remaining = crop_claim & ~carved
                widths = remaining.sum(axis=1)
                nz_rows = np.nonzero(widths)[0]
                if len(nz_rows):
                    top = int(nz_rows[0])
                    max_width = int(widths.max())
                    split_row = None
                    for s in range(
                            top + COLUMN_MIN_HEIGHT,
                            remaining.shape[0]):
                        if widths[s] \
                                < COLUMN_MIN_WIDENING_FRAC \
                                * max_width:
                            continue
                        col_max = int(
                            widths[top:s].max())
                        if col_max \
                                > COLUMN_MAX_WIDTH_FRAC \
                                * max_width \
                                or widths[s] \
                                < COLUMN_MIN_WIDENING_RATIO \
                                * col_max:
                            continue
                        split_row = s
                        break
                    if split_row is not None:
                        column = remaining.copy()
                        column[split_row:] = False
                        column_px = int(column.sum())
                        remainder_px = int(
                            remaining.sum()) - column_px
                        if column_px >= COLUMN_MIN_PX \
                                and remainder_px \
                                >= column_px:
                            colour = _median_colour(
                                rgba[y0:y1, x0:x1], column)
                            canvas_mask = np.zeros(
                                shape, bool)
                            canvas_mask[y0:y1,
                                        x0:x1] = column
                            dil = ndimage.binary_dilation(
                                canvas_mask,
                                structure=np.ones((3, 3))) \
                                & ~canvas_mask
                            touches = {}
                            for o in ventries:
                                if o is e or o["family"] \
                                        not in \
                                        GARMENT_FAMILIES \
                                        or o["family"] \
                                        == e["family"] \
                                        or o["median"] \
                                        is None \
                                        or o["rgba"].shape[:2] \
                                        != shape:
                                    continue
                                if int((canvas_mask
                                        & o["claimed"])
                                       .sum()):
                                    continue
                                c = int((dil
                                         & o["claimed"])
                                        .sum())
                                if c:
                                    touches[o["name"]] = \
                                        (c, o)
                            total_touch = sum(
                                c for c, _o
                                in touches.values())
                            if touches and colour \
                                    is not None:
                                touch_px, target = max(
                                    touches.values(),
                                    key=lambda t: t[0])
                                colour_dist = float(
                                    np.sqrt(
                                        ((colour
                                          - target["median"])
                                         ** 2).sum()))
                                if touch_px \
                                        >= COLUMN_MIN_TOUCH_PX \
                                        and touch_px \
                                        >= COLUMN_MIN_TOUCH_SHARE \
                                        * total_touch \
                                        and colour_dist \
                                        <= COLUMN_MAX_COLOUR_DIST:
                                    carved |= column
                                    row["column_px"] = \
                                        column_px
                                    img = rehome_imgs \
                                        .setdefault(
                                            target["name"],
                                            np.zeros(
                                                shape + (4,),
                                                np.uint8))
                                    img[y0:y1, x0:x1][
                                        column] = \
                                        rgba[y0:y1,
                                             x0:x1][column]
                                    agg = receivers \
                                        .setdefault(
                                            target["name"], {
                                                "receiver":
                                                    target[
                                                        "name"],
                                                "px": 0,
                                                "donors": {}})
                                    agg["px"] += column_px
                                    agg["donors"][e["name"]] \
                                        = agg["donors"].get(
                                            e["name"], 0) \
                                        + column_px
                                    ys_c, xs_c = np.nonzero(
                                        column)
                                    row["clusters"].append({
                                        "receiver":
                                            target["name"],
                                        "px": column_px,
                                        "bbox": [
                                            int(xs_c.min())
                                            + x0,
                                            int(ys_c.min())
                                            + y0,
                                            int(xs_c.max())
                                            + 1 + x0,
                                            int(ys_c.max())
                                            + 1 + y0],
                                        "disposition":
                                            "carved-rehome",
                                        "colour_dist_receiver":
                                            round(
                                                colour_dist,
                                                1),
                                        "colour_dist_donor":
                                            round(float(
                                                np.sqrt(
                                                    ((colour
                                                      - prototype)
                                                     ** 2)
                                                    .sum())),
                                                1),
                                        "max_thickness_px":
                                            round(float(
                                                ndimage
                                                .distance_transform_edt(
                                                    column)
                                                .max()), 2),
                                        "receiver_gap_px": 0.0,
                                        "column_rehome": True,
                                        "column_touch_px":
                                            touch_px,
                                        "column_split_row":
                                            int(split_row
                                                + y0)})

            # Limb-mass separation (cycle 5378): a second
            # major skin component of a leg/arm base
            # section, vertically disjoint from the
            # largest component, is a separate piece
            # fused by label (John's leg-l thigh + chest-
            # height skin mass).  Cut to its own sided
            # piece section in source colours; never
            # renamed hands/arm (B2 pending).  A mass
            # overlapping the main mass in y or off the
            # donor skin colour stays.
            if e["parsed"]["base"] in LIMB_SPLIT_BASES \
                    and not e["parsed"]["piece"]:
                _kept = crop_claim & ~carved
                _comps = _components(_kept)
                if len(_comps) >= 2:
                    _main_px, _main_sl = _comps[0][:2]
                    for _px, _sl, _ccrop in _comps[1:]:
                        # Strictly smaller than the main
                        # mass: equal masses give no honest
                        # main/candidate assignment.
                        if _px >= _main_px or _px \
                                < LIMB_SPLIT_MIN_PX or _px \
                                < LIMB_SPLIT_MIN_SHARE \
                                * claimed_px:
                            continue
                        _gap = max(
                            _main_sl[0].start - _sl[0].stop,
                            _sl[0].start - _main_sl[0].stop)
                        if _gap < LIMB_SPLIT_MIN_Y_GAP:
                            continue
                        _full = np.zeros(crop_claim.shape,
                                         bool)
                        _full[_sl] = _ccrop
                        _colour = _median_colour(
                            rgba[y0:y1, x0:x1], _full)
                        _cd = float(np.sqrt(
                            ((_colour - prototype) ** 2)
                            .sum()))
                        if _cd > LIMB_SPLIT_MAX_COLOUR_DIST:
                            continue
                        _base = e["parsed"]["base"]
                        _fname = (
                            f"{_safe(e['name'])}_cut"
                            f"{len(cut_imgs) + 1}.png")
                        _ys, _xs = np.nonzero(_full)
                        _bbox = [int(_xs.min()) + x0,
                                 int(_ys.min()) + y0,
                                 int(_xs.max()) + 1 + x0,
                                 int(_ys.max()) + 1 + y0]
                        row["clusters"].append({
                            "receiver": None, "px": _px,
                            "bbox": _bbox,
                            "colour_dist_receiver": None,
                            "colour_dist_donor":
                                round(_cd, 1),
                            "max_thickness_px": round(float(
                                ndimage
                                .distance_transform_edt(
                                    _full).max()), 2),
                            "receiver_gap_px": None,
                            "disposition": "cut-own-piece",
                            "cut_base": _base,
                            "limb_mass": True,
                            "limb_y_gap_px": int(_gap),
                            "cut_parts": [{
                                "base": _base,
                                "side":
                                    e["parsed"]["side"],
                                "px": _px,
                                "bbox": _bbox,
                                "cut_file": _fname}],
                            "cut_file": _fname,
                            "cut_px": _px})
                        carved |= _full
                        _img = np.zeros(shape + (4,),
                                        np.uint8)
                        _img[y0:y1, x0:x1][_full] = \
                            rgba[y0:y1, x0:x1][_full]
                        cut_imgs[_fname] = _img
                        row["limb_split_px"] = \
                            row.get("limb_split_px", 0) + _px

            kept_mask = crop_claim & ~carved
            kept_comps = _components(kept_mask)
            kept_px = int(kept_mask.sum())
            carved_px = int(carved.sum())
            unresolved_px = int((unresolved & kept_mask).sum())
            second_before = e["comps"][1][0] \
                if len(e["comps"]) > 1 else 0
            second_after = kept_comps[1][0] \
                if len(kept_comps) > 1 else 0
            row.update(
                line_art_px=int(line_art.sum()),
                far_px=int(far.sum()),
                carved_px=carved_px,
                cut_px=sum(c.get("cut_px", c["px"])
                           for c in row["clusters"]
                           if c["disposition"]
                           == "cut-own-piece"),
                foreign_unresolved_px=unresolved_px,
                kept_own_px=kept_px - unresolved_px,
                components_after=len(kept_comps),
                largest_share_after=round(
                    kept_comps[0][0] / kept_px, 4)
                if kept_px and kept_comps else None,
                second_mass_before_px=second_before,
                second_mass_after_px=second_after,
                hole_px_before=_hole_px(claimed),
                hole_px_after=_hole_px(
                    np.pad(kept_mask, ((y0, shape[0] - y1),
                                       (x0, shape[1] - x1)))),
            )
            row["accounting_ok"] = (
                row["kept_own_px"] + carved_px + unresolved_px
                == claimed_px)
            if not carved_px:
                row["verdict"] = "no-foreign-cluster"
            elif kept_px and second_after >= 0.05 * kept_px \
                    and second_after > second_before:
                row["verdict"] = "carve-splits-donor"
            elif row["largest_share_after"] is not None \
                    and row["largest_share_after"] >= 0.95:
                row["verdict"] = "clean-piece"
            else:
                row["verdict"] = "still-fragmented"
            row["clusters"].sort(key=lambda c: -c["px"])
            donor_rows.append(row)

            cleaned = rgba.copy()
            cleaned[y0:y1, x0:x1][carved] = 0
            # Two donors sharing a basename (layers/a/x.png,
            # layers/b/x.png) must not silently overwrite each
            # other's cleaned copy (cycle 5202, mirror of
            # debris 5196).
            fname = _safe(os.path.basename(e["file"]))
            if fname in cleaned_used:
                stem, ext = os.path.splitext(fname)
                n = 2
                while f"{stem}_{n}{ext}" in cleaned_used:
                    n += 1
                fname = f"{stem}_{n}{ext}"
            cleaned_used.add(fname)
            row["cleaned_file"] = fname
            Image.fromarray(cleaned).save(
                os.path.join(out_dir, "cleaned", fname))
            comp = composite[y0:y1, x0:x1]
            comp[kept_mask] = (120, 120, 120, 255)
            comp[unresolved & kept_mask] = (240, 210, 0, 255)
            comp[carved] = (235, 50, 40, 255)

        prefix = (view or "single") + "_foreign"
        comp_name = f"{prefix}_composite.png"
        Image.fromarray(composite).save(
            os.path.join(out_dir, comp_name))
        for receiver, img in rehome_imgs.items():
            Image.fromarray(img).save(os.path.join(
                out_dir, "rehomed",
                _safe(receiver) + "_additions.png"))
        if cut_imgs:
            os.makedirs(os.path.join(out_dir, "cut"),
                        exist_ok=True)
            for fname, img in cut_imgs.items():
                Image.fromarray(img).save(
                    os.path.join(out_dir, "cut", fname))
        if trim_imgs:
            os.makedirs(os.path.join(out_dir, "trim"),
                        exist_ok=True)
            for fname, img in trim_imgs.items():
                Image.fromarray(img).save(
                    os.path.join(out_dir, "trim", fname))
        report["views"].append({
            "view": view,
            "donors": sorted(donor_rows,
                             key=lambda r: -r["claimed_px"]),
            "receivers": sorted(receivers.values(),
                                key=lambda r: -r["px"]),
            "files": {"composite": comp_name},
        })

    if not report["views"]:
        # Named even beside other problems (cycle 5269): a
        # combined-only manifest names its unknown layer AND
        # the omission, so neither reads as the whole story.
        report["problems"].append(
            "no judgeable layers in manifest -- nothing to carve "
            "(omission, not a clean pass)")
    _write_report(report, out_dir)
    return report


def format_report(report):
    lines = [f"foreign-carve prototype: {report['dir']}"]
    for problem in report["problems"]:
        lines.append(f"  PROBLEM: {problem}")
    ex = report["excluded"]
    if ex["inpainted"] or ex["scene"]:
        lines.append(f"  excluded: {ex['inpainted']} _inpainted, "
                     f"{ex['scene']} scene layer(s)")
    for view in report["views"]:
        lines.append(f"  view {view['view'] or 'single'}:")
        for row in view["donors"]:
            if row.get("empty"):
                lines.append(f"    {row['name']}: empty")
                continue
            if not row["carved_px"] \
                    and not row["foreign_unresolved_px"]:
                continue
            lines.append(
                f"    {row['name']}: {row['claimed_px']}px -> "
                f"carved {row['carved_px']}px, "
                f"foreign-unresolved "
                f"{row['foreign_unresolved_px']}px, kept-own "
                f"{row['kept_own_px']}px (line-art "
                f"{row['line_art_px']}px); components "
                f"{row['components_before']}->"
                f"{row['components_after']}, largest share "
                f"{row['largest_share_after']}, holes "
                f"{row['hole_px_before']}->{row['hole_px_after']}; "
                f"verdict {row['verdict']}; accounting "
                f"{'OK' if row['accounting_ok'] else 'MISMATCH'}")
            for c in row["clusters"][:8]:
                lines.append(
                    f"      {c['disposition']}: {c['px']}px bbox "
                    f"{c['bbox']}"
                    + (f" -> {c['receiver']} (dist "
                       f"{c['colour_dist_receiver']} vs donor "
                       f"{c['colour_dist_donor']}, thickness "
                       f"{c['max_thickness_px']}px)"
                       if c["receiver"] else " (no receiver match)"))
        for rec in view["receivers"]:
            donors = ", ".join(f"{d} {px}px"
                               for d, px in rec["donors"].items())
            lines.append(f"    rehome -> {rec['receiver']}: "
                         f"{rec['px']}px from {donors}")
    lines.append(f"  prototype output: {report['out']} "
                 "(input folder untouched; split applies this "
                 "judge only behind --clean-foreign)")
    return "\n".join(lines)


def apply_foreign_carve(result_dir, evidence_dir=None):
    """Apply clean-piece donor carves in place.

    Loop cycle 5303 (research queue item 2, second Batch B
    wiring step): judge the written layers of ``result_dir``
    and, only when the judge names no problems, replace each
    ``clean-piece`` donor file with its cleaned copy and
    merge its carved px into the named receivers where they
    do not already claim (alpha > 12).  A donor verdicted
    ``carve-splits-donor`` or ``still-fragmented`` is
    withheld whole: its carved px stay in the donor and are
    filtered out of the receiver additions by the applied
    donors' carved masks (original claimed minus cleaned
    claimed), so a withheld cluster never reaches a receiver
    through the aggregated additions PNG.  Duplicate judged
    donor names refuse the whole apply.  Returns a summary
    dict; ``applied`` False means no file was modified.
    """
    import shutil
    import tempfile

    import numpy as np
    from PIL import Image

    summary = {"applied": False, "changed": [], "receivers": {},
               "carved_px": 0, "added_px": 0,
               "overlap_skipped_px": 0, "withheld_px": 0,
               "withheld": {}, "unresolved_px": 0,
               "created": [], "cut_px": 0, "defects": [],
               "reunified": [], "leftover_rehomed": [],
               "trim_rehomed": [], "cuff_rehomed": [],
               "hair_debris_rehomed": [], "removed": [],
               "column_rehomed": [], "limb_split": [],
               "dropped_speck_px": 0,
               "dropped_speck_components": 0,
               "problems": []}
    manifest, problem = _load_manifest(result_dir)
    if problem or not isinstance(manifest, dict) \
            or not isinstance(manifest.get("layers"), list):
        summary["problems"].append(
            problem or "manifest.json is not a usable layer "
            "manifest; foreign carve not applied")
        return summary
    records = {}
    for layer in manifest["layers"]:
        if isinstance(layer, dict) \
                and isinstance(layer.get("name"), str) \
                and isinstance(layer.get("file"), str):
            records.setdefault(layer["name"], []).append(layer)

    own_tmp = evidence_dir is None
    judge_dir = evidence_dir or tempfile.mkdtemp(
        prefix="amvcharsplit_foreign_")
    try:
        report = carve_foreign(result_dir, judge_dir)
        summary["excluded"] = report["excluded"]
        if report["problems"]:
            summary["problems"] = list(report["problems"])
            return summary
        rows = [row for view in report["views"]
                for row in view["donors"]]
        names = [row["name"] for row in rows]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            summary["problems"].append(
                "duplicate judged donor name(s) "
                + ", ".join(dupes)
                + "; foreign carve not applied (a name-only "
                "mapping could carve the wrong plate)")
            return summary
        def _withhold_reason(row):
            if row["verdict"] != "clean-piece":
                # Cut-to-own-piece exception (cycle 5362):
                # cutting the fused garment out of John's
                # leg-l/leg-r verdicts carve-splits-donor
                # because the skin remainder is itself
                # several masses (clasped hands + lower leg)
                # the fusion was hiding.  Withholding would
                # perpetuate the fused leg; the cut applies
                # and the fragmented remainder is named as
                # a defect, staying visible in the donor.
                if not (((row.get("cut_px") or 0)
                          > (row.get("limb_split_px")
                             or 0))
                         # A limb-mass cut alone (cycle
                         # 5378) does not unlock the
                         # exception: unrelated carved
                         # clusters in a still-fragmented
                         # donor stay withheld whole.
                         or row.get("hair_debris_px")
                         # Cuff-only exception (cycle
                         # 5373): John's leg-l remainder is
                         # hands + thigh, fragmented before
                         # the cuff carve and unchanged in
                         # kind by it; withholding would
                         # keep the cuffs labelled leg.
                         or (row.get("cuff_px")
                             and row["cuff_px"]
                             == row.get("carved_px"))
                         # Column-only exception (cycle
                         # 5374): the skirt remainder was
                         # fragmented before the jacket
                         # panel column carve; withholding
                         # would keep the panel labelled
                         # bottomwear.
                         or (row.get("column_px")
                             and row["column_px"]
                             == row.get("carved_px"))
                        and row["verdict"] in (
                            "carve-splits-donor",
                            "still-fragmented")):
                    # Hair-debris exception (cycle 5371):
                    # the donor was strand debris labelled
                    # as a garment; its remainder is more
                    # debris, named as a defect, and
                    # withholding would keep the strand
                    # that borders its hair section
                    # labelled topwear.
                    return row["verdict"]
            # A carved cluster that does not touch its
            # receiver would land as a detached strip in that
            # section (cycle 5303 stored measurement:
            # footwear sole highlight -> back hair at foot
            # level, skirt cluster -> detached above leg-l).
            if any(c["disposition"] == "carved-rehome"
                   and (c.get("receiver_gap_px") is None
                        or c["receiver_gap_px"] > 1.5)
                   # Strand-tip exception (cycle 5375):
                   # an exact-hair-colour tip within the
                   # speck gap of its lock is that lock's
                   # fragment, detached by the garment in
                   # front of it, not a colour match
                   # landing nowhere.
                   and not (c.get("hair_debris_rehome")
                            and c["receiver_gap_px"]
                            <= HAIR_DEBRIS_TIP_MAX_GAP)
                   for c in row["clusters"]):
                return "receiver-gap"
            return None

        applied_rows = [r for r in rows if r.get("carved_px")
                        and _withhold_reason(r) is None]
        receiver_names = sorted({
            c["receiver"] for r in applied_rows
            for c in r["clusters"]
            if c["disposition"] == "carved-rehome"
            and c["receiver"]})
        missing = [n for n in names + receiver_names
                   if len(records.get(n, [])) != 1]
        if missing:
            summary["problems"].append(
                "judged donor/receiver layer(s) without exactly "
                "one manifest record: "
                + ", ".join(sorted(set(missing)))
                + "; foreign carve not applied")
            return summary
        for row in rows:
            summary["unresolved_px"] += \
                row.get("foreign_unresolved_px", 0)
            if row.get("carved_px") \
                    and _withhold_reason(row) is not None:
                summary["withheld_px"] += row["carved_px"]
                summary["withheld"][row["name"]] = {
                    "px": row["carved_px"],
                    "verdict": row["verdict"],
                    "reason": _withhold_reason(row)}
        # Validate cut plates before modifying any file
        # (cycle 5362): a mismatch refuses the whole apply.
        for row in applied_rows:
            for c in row["clusters"]:
                if c["disposition"] != "cut-own-piece":
                    continue
                for part in _cut_parts(c):
                    try:
                        comp = np.array(Image.open(os.path.join(
                            judge_dir, "cut", part["cut_file"])
                        ).convert("RGBA"))
                        got = int((comp[..., 3]
                                   > CLAIM_ALPHA).sum())
                    except Exception as e:     # noqa: BLE001
                        got = -1
                        summary["problems"].append(
                            f"{row['name']}: cut plate "
                            f"unreadable ({e}); foreign carve "
                            "not applied")
                        return summary
                    if got != part["px"]:
                        summary["problems"].append(
                            f"{row['name']}: judged cut part "
                            f"{part['px']}px reads {got}px on "
                            "its plate; foreign carve not "
                            "applied")
                        return summary
        # Applied carved mask per canvas shape: additions px
        # outside it came from a withheld donor and must not
        # reach any receiver.
        applied_mask = {}
        for row in applied_rows:
            orig = np.array(Image.open(os.path.join(
                result_dir,
                records[row["name"]][0]["file"])).convert("RGBA"))
            cleaned = np.array(Image.open(os.path.join(
                judge_dir, "cleaned",
                row["cleaned_file"])).convert("RGBA"))
            carved = (orig[..., 3] > CLAIM_ALPHA) \
                & ~(cleaned[..., 3] > CLAIM_ALPHA)
            shape = carved.shape
            applied_mask[shape] = carved \
                if shape not in applied_mask \
                else applied_mask[shape] | carved
            summary["carved_px"] += row["carved_px"]
            # Drop speck components the carve itself creates
            # (donor-colour islands the foreign mass enclosed;
            # cycle 5303: arm-r gained 27 speck components and
            # a fresh QA debris flag).  A cleaned speck that
            # overlaps a pre-existing speck component is that
            # speck, not carve debris, and stays.
            from scipy import ndimage
            orig_claim = orig[..., 3] > CLAIM_ALPHA
            clean_claim = cleaned[..., 3] > CLAIM_ALPHA
            lab, _n = ndimage.label(
                orig_claim, structure=np.ones((3, 3)))
            sizes = np.bincount(lab.ravel())
            speck_before = np.isin(
                lab, [i for i in range(1, len(sizes))
                      if sizes[i] <= 5])
            lab, _n = ndimage.label(
                clean_claim, structure=np.ones((3, 3)))
            sizes = np.bincount(lab.ravel())
            for i in range(1, len(sizes)):
                if sizes[i] <= 5:
                    comp = lab == i
                    if not (comp & speck_before).any():
                        cleaned[comp] = 0
                        summary["dropped_speck_px"] += int(sizes[i])
                        summary["dropped_speck_components"] += 1
            Image.fromarray(cleaned).save(os.path.join(
                result_dir, records[row["name"]][0]["file"]))
            summary["changed"].append(row["name"])
            if row["verdict"] != "clean-piece":
                summary["defects"].append(
                    f"{row['name']}: remainder after garment "
                    f"cut is {row['verdict']} "
                    f"({row['components_after']} components, "
                    f"largest share "
                    f"{row['largest_share_after']}); "
                    + ("the debris donor is emptied whole "
                       "and its section removed below"
                       if row.get("hair_debris_px")
                       and row["hair_debris_px"]
                           == row["claimed_px"]
                       else "strand debris that touches no "
                       "hair section stays visible in the "
                       "donor, not laundered as a garment"
                       if row.get("hair_debris_px")
                       and not row.get("cut_px")
                       else "skin masses the fusion hid "
                       "stay visible in the donor, not "
                       "laundered as one piece"))
            for c in row["clusters"]:
                if c["disposition"] == "carved-rehome" \
                        and c["receiver"]:
                    agg = summary["receivers"].setdefault(
                        c["receiver"],
                        {"px": 0, "donors": {}, "added_px": 0})
                    agg["px"] += c["px"]
                    agg["donors"][row["name"]] = \
                        agg["donors"].get(row["name"], 0) + c["px"]
                    if c.get("trim_rehome"):
                        summary["trim_rehomed"].append({
                            "donor": row["name"],
                            "target": c["receiver"],
                            "px": c["px"],
                            "touch_px":
                                c.get("trim_touch_px")})
                        records[c["receiver"]][0].setdefault(
                            "trim_rehome", []).append({
                                "donor": row["name"],
                                "px": c["px"],
                                "touch_px":
                                    c.get("trim_touch_px"),
                                "note": (
                                    "saturated accent trim "
                                    "fused with skin; joined "
                                    "the garment section it "
                                    "borders (cycle 5370)")})
                        summary["defects"].append(
                            f"{c['receiver']}: {c['px']}px "
                            "of saturated accent trim "
                            f"fused in {row['name']} joined "
                            "this garment section (touching "
                            f"{c.get('trim_touch_px')}px); "
                            "skin masses stay in the donor")
                    if c.get("cuff_rehome"):
                        summary["cuff_rehomed"].append({
                            "donor": row["name"],
                            "target": c["receiver"],
                            "px": c["px"],
                            "touch_px":
                                c.get("cuff_touch_px")})
                        records[c["receiver"]][0].setdefault(
                            "cuff_rehome", []).append({
                                "donor": row["name"],
                                "px": c["px"],
                                "touch_px":
                                    c.get("cuff_touch_px"),
                                "note": (
                                    "neutral cuff trim "
                                    "fused with skin; joined "
                                    "the garment section it "
                                    "borders (cycle 5373)")})
                        summary["defects"].append(
                            f"{c['receiver']}: {c['px']}px "
                            "of neutral cuff trim fused in "
                            f"{row['name']} joined this "
                            "garment section (touching "
                            f"{c.get('cuff_touch_px')}px); "
                            "skin masses stay in the donor")
                    if c.get("column_rehome"):
                        summary["column_rehomed"].append({
                            "donor": row["name"],
                            "target": c["receiver"],
                            "px": c["px"],
                            "touch_px":
                                c.get("column_touch_px")})
                        records[c["receiver"]][0].setdefault(
                            "column_rehome", []).append({
                                "donor": row["name"],
                                "px": c["px"],
                                "touch_px":
                                    c.get("column_touch_px"),
                                "note": (
                                    "narrow garment panel "
                                    "column fused to this "
                                    "piece's donor; joined "
                                    "the garment section it "
                                    "borders (cycle 5374)")})
                        summary["defects"].append(
                            f"{c['receiver']}: {c['px']}px "
                            "garment panel column fused "
                            f"to {row['name']} joined this "
                            "garment section (touching "
                            f"{c.get('column_touch_px')}px); "
                            "the donor remainder stays "
                            "visible as its own section")
                    if c.get("hair_debris_rehome"):
                        summary["hair_debris_rehomed"].append({
                            "donor": row["name"],
                            "target": c["receiver"],
                            "px": c["px"],
                            "touch_px": c.get(
                                "hair_debris_touch_px")})
                        records[c["receiver"]][0].setdefault(
                            "hair_debris_rehome",
                            []).append({
                                "donor": row["name"],
                                "px": c["px"],
                                "touch_px": c.get(
                                    "hair_debris_touch_px"),
                                "gap_px": c.get(
                                    "hair_debris_gap_px"),
                                "note": (
                                    "hair strand debris "
                                    "labelled as a garment; "
                                    "joined the hair section "
                                    "it borders or tips "
                                    "(cycles 5371/5375)")})
                        summary["defects"].append(
                            f"{c['receiver']}: {c['px']}px "
                            "of hair strand debris "
                            f"labelled {row['name']} joined "
                            "this hair section ("
                            + (f"strand tip "
                               f"{c.get('hair_debris_gap_px')}"
                               "px from the lock"
                               if c.get("hair_debris_gap_px")
                               else "touching/overlapping "
                               f"{c.get('hair_debris_touch_px')}"
                               "px")
                            + "); debris with no hair "
                            "evidence stays in the donor")
        # Cut-to-own-piece garment masses (cycle 5362;
        # bridge-split hosiery part cycle 5363): create each
        # part as its own section, original colours, never
        # merged into the existing garment plate and never
        # into footwear.  The donor's cleaned copy already
        # excludes the cut px (bridge strokes stay in it).
        import re as _re
        next_id = 1
        for layer in manifest["layers"]:
            m = _re.match(r"L([0-9]+)$",
                          str(layer.get("id", ""))) \
                if isinstance(layer, dict) else None
            if m:
                next_id = max(next_id, int(m.group(1)) + 1)
        used_names = set(records)
        cut_mask = {}
        # Collect cut parts before creating any section
        # (cycle 5365): the same garment cut in halves from
        # two donors (John's skirt from leg-l + leg-r) must
        # reunify into one section, which needs every part
        # in hand first.  Validation still refuses the whole
        # apply before any cut file is written.
        entries = []
        for row in applied_rows:
            for c in row["clusters"]:
                if c["disposition"] != "cut-own-piece":
                    continue
                for part in _cut_parts(c):
                    comp = np.array(Image.open(os.path.join(
                        judge_dir, "cut", part["cut_file"])
                    ).convert("RGBA"))
                    claim = comp[..., 3] > CLAIM_ALPHA
                    if int(claim.sum()) != part["px"]:
                        summary["problems"].append(
                            f"{row['name']}: judged cut part "
                            f"{part['px']}px reads "
                            f"{int(claim.sum())}px on its plate; "
                            "foreign carve not applied")
                        return summary
                    shape = claim.shape
                    cut_mask[shape] = claim \
                        if shape not in cut_mask \
                        else cut_mask[shape] | claim
                    entries.append({"row": row, "cluster": c,
                                    "part": part, "comp": comp,
                                    "claim": claim})
        # Same-garment reunification (cycle 5365): union-find
        # over cut parts passing every guard in the constants
        # comment.  Parts from one donor were split on
        # purpose (bridge/seam) and never reunify; hosiery
        # is sided and not a garment family here.
        from scipy import ndimage as _ndi
        _parent = list(range(len(entries)))

        def _find(i):
            while _parent[i] != i:
                _parent[i] = _parent[_parent[i]]
                i = _parent[i]
            return i

        reunify_notes = {}
        for i in range(len(entries)):
            for j in range(i + 1, len(entries)):
                a, b = entries[i], entries[j]
                base_a = a["part"]["base"]
                if base_a != b["part"]["base"] \
                        or base_a not in GARMENT_FAMILIES \
                        or a["row"]["name"] == b["row"]["name"] \
                        or a["claim"].shape != b["claim"].shape \
                        or parse_layer_name(a["row"]["name"])["view"] \
                        != parse_layer_name(b["row"]["name"])["view"]:
                    continue
                if (a["claim"] & b["claim"]).any():
                    continue
                touch = int((_ndi.binary_dilation(
                    a["claim"], np.ones((3, 3)))
                    & b["claim"]).sum())
                if touch < REUNIFY_MIN_TOUCH_PX:
                    continue
                dist = float(np.linalg.norm(
                    _median_colour(a["comp"], a["claim"])
                    - _median_colour(b["comp"], b["claim"])))
                if dist > REUNIFY_MAX_COLOUR_DIST:
                    continue

                def _yrange(e):
                    ys = np.nonzero(e["claim"])[0]
                    return int(ys.min()), int(ys.max()) + 1

                a0, a1 = _yrange(a)
                b0, b1 = _yrange(b)
                if max(0, min(a1, b1) - max(a0, b0)) \
                        < REUNIFY_MIN_Y_OVERLAP_FRAC \
                        * min(a1 - a0, b1 - b0):
                    continue
                ri, rj = _find(i), _find(j)
                if ri != rj:
                    _parent[rj] = ri
                reunify_notes[(i, j)] = (touch, round(dist, 1))
        _groups = {}
        for i in range(len(entries)):
            _groups.setdefault(_find(i), []).append(i)
        for idxs in _groups.values():
            group = [entries[i] for i in idxs]
            row = group[0]["row"]
            c = group[0]["cluster"]
            part = group[0]["part"]
            comp = np.zeros_like(group[0]["comp"])
            claim = np.zeros_like(group[0]["claim"])
            for e in group:
                comp[e["claim"]] = e["comp"][e["claim"]]
                claim |= e["claim"]
            reunified = len(group) > 1
            donors = [e["row"]["name"] for e in group]
            note_pairs = [v for (i, j), v
                          in reunify_notes.items()
                          if i in idxs and j in idxs]
            view = parse_layer_name(row["name"])["view"]
            prefix = f"{view} " if view else ""
            base = part["base"]
            # Cross-stage reunification (cycle 5366): the
            # same garment may already have a piece section
            # cut by an earlier stage (John's jacket:
            # topwear piece 01 sleeves/shoulders from
            # neck-clean, torso cut here from leg-l --
            # touching 135px, zero overlap, same median).
            # A cut group tiling an EXISTING same-base
            # piece section under the 5365 guards joins
            # that section instead of creating piece NN+1.
            # Never the base garment plate (a completed
            # redraw, not cut visible mass), never a piece
            # created in this apply or split from one of
            # this group's donors (deliberate seam/bridge
            # splits stay split), and an ambiguous match
            # (two existing pieces pass) merges into
            # neither.  The existing plate is read now,
            # after donor cleaning, so a piece that was
            # itself carved this apply is judged as shipped.
            if base in GARMENT_FAMILIES:
                _matches = []
                for _name in sorted(used_names):
                    _parsed = parse_layer_name(_name)
                    if _parsed["base"] != base \
                            or _parsed["view"] != view \
                            or not _parsed["piece"] \
                            or len(records.get(_name, [])) != 1 \
                            or _name in {
                                r["name"] for r in
                                summary["created"]}:
                        continue
                    _rec = records[_name][0]
                    _from = {_rec.get("split_from")} | set(
                        _rec.get("split_from_all") or [])
                    if _from & set(donors):
                        continue
                    try:
                        _plate = np.array(Image.open(
                            os.path.join(
                                result_dir, _rec["file"])
                        ).convert("RGBA"))
                    except Exception:   # noqa: BLE001
                        continue
                    if _plate.shape[:2] != claim.shape:
                        continue
                    _claim = _plate[..., 3] > CLAIM_ALPHA
                    if not _claim.any() \
                            or (_claim & claim).any():
                        continue
                    _touch = int((_ndi.binary_dilation(
                        claim, np.ones((3, 3)))
                        & _claim).sum())
                    if _touch < REUNIFY_MIN_TOUCH_PX:
                        continue
                    _dist = float(np.linalg.norm(
                        _median_colour(comp, claim)
                        - _median_colour(_plate, _claim)))
                    if _dist > REUNIFY_MAX_COLOUR_DIST:
                        continue
                    _ys = np.nonzero(claim)[0]
                    _eys = np.nonzero(_claim)[0]
                    _a0, _a1 = int(_ys.min()), \
                        int(_ys.max()) + 1
                    _b0, _b1 = int(_eys.min()), \
                        int(_eys.max()) + 1
                    if max(0, min(_a1, _b1)
                           - max(_a0, _b0)) \
                            < REUNIFY_MIN_Y_OVERLAP_FRAC \
                            * min(_a1 - _a0, _b1 - _b0):
                        continue
                    _matches.append((_name, _rec, _plate,
                                     _claim, _touch,
                                     round(_dist, 1)))
                if len(_matches) > 1:
                    summary["defects"].append(
                        f"{base} cut from "
                        f"{' + '.join(donors)} tiles "
                        f"{len(_matches)} existing {base} "
                        "piece sections ("
                        + ", ".join(m[0] for m in _matches)
                        + "); ambiguous, kept as its own "
                        "section, merged into neither")
                elif _matches:
                    (_name, _rec, _plate, _claim,
                     _touch, _dist) = _matches[0]
                    _plate[claim] = comp[claim]
                    Image.fromarray(_plate).save(
                        os.path.join(result_dir,
                                     _rec["file"]))
                    _union = _claim | claim
                    _ys, _xs = np.nonzero(_union)
                    _rec["pixels"] = int(_union.sum())
                    _rec["bbox"] = [
                        int(_xs.min()), int(_ys.min()),
                        int(_xs.max()) + 1,
                        int(_ys.max()) + 1]
                    _rec["pivot"] = [float(_xs.mean()),
                                     float(_ys.mean())]
                    _all = list(
                        _rec.get("split_from_all")
                        or ([_rec["split_from"]]
                            if _rec.get("split_from")
                            else []))
                    for _d in donors:
                        if _d not in _all:
                            _all.append(_d)
                    _rec["split_from_all"] = _all
                    _rec.setdefault(
                        "reunified_cut", []).append({
                            "donors": donors,
                            "added_px": int(claim.sum()),
                            "touch_px": _touch,
                            "colour_dist": _dist,
                            "note": (
                                "same garment cut across "
                                "stages; joined existing "
                                f"{base} piece section "
                                "(touching border, zero "
                                "overlap, same median "
                                "colour) -- one garment, "
                                "one section (cycle 5366)")})
                    if _name not in summary["changed"]:
                        summary["changed"].append(_name)
                    summary["cut_px"] += int(claim.sum())
                    summary["reunified"].append({
                        "name": _name, "base": base,
                        "donors": donors,
                        "px": int(_union.sum()),
                        "added_px": int(claim.sum()),
                        "existing": True,
                        "touch_px": _touch,
                        "colour_dist": _dist})
                    summary["defects"].append(
                        f"{_name}: {int(claim.sum())}px "
                        f"{base} mass cut out of "
                        f"{' + '.join(donors)} reunified "
                        "into the existing piece section "
                        f"(touching {_touch}px, zero "
                        "overlap, median colour distance "
                        f"{_dist}); one garment cut across "
                        "stages is one section, not piece "
                        "halves; not merged into the base "
                        "garment plate, not footwear and "
                        "no longer labelled as the skin "
                        "donor")
                    continue
            nums = [parse_layer_name(n)["piece"]
                    for n in used_names
                    if parse_layer_name(n)["base"] == base
                    and parse_layer_name(n)["view"] == view
                    and parse_layer_name(n)["piece"]
                    and (base not in LIMB_SPLIT_BASES
                         or parse_layer_name(n)["side"]
                         == part.get("side"))]
            piece_no = (max(nums) + 1) if nums else 1
            new_name = f"{prefix}{base} piece {piece_no:02d}"
            if base in LIMB_SPLIT_BASES and part.get("side"):
                # Sided piece (cycle 5378): the separated
                # skin mass keeps its donor's side, never
                # a guessed hands/arm name (B2 pending).
                new_name = (f"{prefix}{base}-"
                            f"{part['side']} piece "
                            f"{piece_no:02d}")
            if base == "hosiery" and part.get("side"):
                sided = (f"{prefix}hosiery-"
                         f"{part['side']}")
                if sided not in used_names:
                    new_name = sided
            if new_name in used_names:
                summary["problems"].append(
                    f"{new_name}: cut name already exists; "
                    "foreign carve not applied")
                return summary
            layer_id = f"L{next_id:03d}"
            next_id += 1
            fname = "layers/{}_{}.png".format(
                layer_id, new_name.replace(" ", "_"))
            os.makedirs(os.path.join(result_dir, "layers"),
                        exist_ok=True)
            Image.fromarray(comp).save(
                os.path.join(result_dir, fname))
            # Parent: hosiery follows the leg it was
            # cut from; a garment piece follows the
            # existing garment section of the same
            # base (skirt spelling included), else the
            # donor it was cut from.
            parent = row["name"] if base == "hosiery" \
                or c.get("limb_mass") \
                else next(
                (n for n in sorted(used_names)
                 if parse_layer_name(n)["base"] == base
                 and parse_layer_name(n)["view"] == view
                 and not parse_layer_name(n)["piece"]
                 and len(records.get(n, [])) == 1),
                row["name"])
            pz = records[parent][0].get("z") \
                if len(records.get(parent, [])) == 1 \
                else None
            if not isinstance(pz, (int, float)) \
                    or isinstance(pz, bool):
                pz = 80
            ys, xs = np.nonzero(claim)
            record = {
                "id": layer_id, "name": new_name,
                "file": fname, "kind": "cutout",
                "z": pz + 1,
                "pivot": [float(xs.mean()),
                          float(ys.mean())],
                "parent": parent,
                "bbox": [int(xs.min()), int(ys.min()),
                         int(xs.max()) + 1,
                         int(ys.max()) + 1],
                "pixels": int(claim.sum()),
                "in_composite": True,
                "taxonomy": {
                    "class": base,
                    "family": CLASSES[base][0],
                    "kind": CLASSES[base][1],
                    "status": CLASSES[base][2],
                    "known": True},
                "split_from": row["name"],
                "foreign_cut": (
                    f"second major skin mass fused by "
                    f"label in {row['name']}, vertically "
                    f"disjoint from its main mass by "
                    f"{c.get('limb_y_gap_px')} rows; cut "
                    f"to its own sided {base} piece "
                    "section in source colours, never "
                    "renamed hands/arm (B2 verdict "
                    "pending, cycle 5378) -- named, not "
                    "laundered"
                    if c.get("limb_mass") else
                    f"garment mass fused in skin-anchor "
                    f"donor {row['name']}; colour receiver "
                    f"{c['receiver']} too small "
                    f"({c['px']}px cluster), garment "
                    f"contact {c.get('cut_contact')}, cut "
                    f"to its own {base} section (cycle "
                    "5362)"
                    + (f"; bridge split (cycle 5363): "
                       f"thin outline bridge rows "
                       f"{c.get('cut_bridge_rows')} over "
                       f"{c.get('cut_bridge_skin_px')}px "
                       "donor skin separated this "
                       "section from the fused garment "
                       "mass, bridge strokes "
                       f"{c.get('cut_bridge_px')}px kept "
                       "in the leg donor"
                       if c.get("cut_bridge_px") else "")
                    + (f"; hem-seam split (cycle 5364): "
                       f"jacket-hem pinch rows "
                       f"{c.get('cut_seam_rows')} "
                       f"({c.get('cut_seam_pinch_width')}px "
                       "wide against "
                       f"{c.get('cut_seam_ref_width')}px "
                       "masses either side) separated "
                       "jacket from skirt"
                       if c.get("cut_seam_rows")
                       and base in ("topwear",
                                    "bottomwear")
                       else "")
                    + ("; fused garment sections "
                       "(jacket/skirt/sock) may still "
                       "ride it"
                       if not c.get("cut_bridge_px")
                       and not c.get("cut_seam_rows")
                       else "")
                    + (f"; reunified (cycle 5365): "
                       f"{len(group)} same-garment "
                       "halves cut from "
                       + " + ".join(donors)
                       + f" tile one {base} section "
                       "(touching border, zero "
                       "overlap, same median colour) "
                       "-- one garment, one section, "
                       "not piece halves"
                       if reunified else "")
                    + " -- named, not laundered"),
            }
            if reunified:
                record["split_from_all"] = donors
                touch_px, colour_dist = note_pairs[0] \
                    if note_pairs else (0, 0.0)
                summary["reunified"].append({
                    "name": new_name, "base": base,
                    "donors": donors,
                    "px": int(claim.sum()),
                    "touch_px": touch_px,
                    "colour_dist": colour_dist})
                summary["defects"].append(
                    f"{new_name}: reunified "
                    f"{len(group)} same-garment halves "
                    f"cut from {' + '.join(donors)} "
                    f"into one {base} section "
                    f"(touching {touch_px}px, zero "
                    "overlap, median colour distance "
                    f"{colour_dist}); one garment is "
                    "one section, not piece halves")
            if c.get("limb_mass"):
                summary["limb_split"].append({
                    "donor": row["name"],
                    "name": new_name,
                    "px": int(claim.sum()),
                    "y_gap_px": c.get("limb_y_gap_px")})
            manifest["layers"].append(record)
            records[new_name] = [record]
            used_names.add(new_name)
            summary["created"].append(record)
            summary["cut_px"] += int(claim.sum())
            summary["defects"].append(
                f"{new_name}: {int(claim.sum())}px "
                f"second major skin mass cut out of "
                f"{row['name']} (vertically disjoint "
                f"from its main mass by "
                f"{c.get('limb_y_gap_px')} rows); own "
                "sided piece section in source colours, "
                "not renamed hands/arm (B2 pending); "
                "the donor keeps its main mass"
                if c.get("limb_mass") else
                f"{new_name}: {int(claim.sum())}px "
                f"{base} mass cut out of {row['name']} "
                f"(colour receiver {c['receiver']} too "
                "small); own section, not merged into "
                "the existing garment, not footwear "
                "and no longer labelled as the skin "
                "donor; "
                + ("; ".join(
                    note for note in (
                        "separated from the fused "
                        "garment mass at the thin "
                        "bridge over donor skin, "
                        "bridge strokes kept in the "
                        "leg donor"
                        if c.get("cut_bridge_px")
                        else "",
                        "separated at the jacket-hem "
                        "seam pinch, jacket and skirt "
                        "are now their own sections"
                        if c.get("cut_seam_rows")
                        and base in ("topwear",
                                     "bottomwear")
                        else "",
                        "fused garment sections may "
                        "still ride it"
                        if not c.get("cut_bridge_px")
                        and not c.get("cut_seam_rows")
                        else "") if note)))
        order = manifest.get("composite_order")
        if summary["created"] and isinstance(order, list):
            for record in summary["created"]:
                pos = len(order)
                for i, other in enumerate(order):
                    recs = records.get(other) or []
                    oz = recs[0].get("z") \
                        if len(recs) == 1 else None
                    if isinstance(oz, (int, float)) \
                            and oz > record["z"]:
                        pos = i
                        break
                order.insert(pos, record["name"])
        for receiver in receiver_names:
            additions = np.array(Image.open(os.path.join(
                judge_dir, "rehomed",
                _safe(receiver) + "_additions.png")
            ).convert("RGBA"))
            claim = (additions[..., 3] > CLAIM_ALPHA) \
                & applied_mask[additions.shape[:2]] \
                & ~cut_mask.get(additions.shape[:2],
                                np.zeros(additions.shape[:2],
                                         bool))
            path = os.path.join(
                result_dir, records[receiver][0]["file"])
            plate = np.array(Image.open(path).convert("RGBA"))
            add = claim & ~(plate[..., 3] > CLAIM_ALPHA)
            plate[add] = additions[add]
            Image.fromarray(plate).save(path)
            summary["added_px"] += int(add.sum())
            summary["overlap_skipped_px"] += int(
                (claim & ~add).sum())
            summary["receivers"][receiver]["added_px"] = \
                int(add.sum())
            if receiver not in summary["changed"]:
                summary["changed"].append(receiver)
        # Cut-donor leftover detail (cycle 5369): the
        # garment cut leaves the garment's own line art
        # and trim in the skin donor (John's leg-l kept
        # 274px of skirt pleat strokes and the bow
        # ribbons; the skirt piece showed white pleat
        # gaps).  A detail-sized leftover component far
        # from the donor's own colour (skin masses --
        # hands, thigh -- stay; B2 verdict pending) that
        # touches one section cut or reunified in this
        # apply dominantly joins that section in source
        # colours.  Ambiguous borders, skin colour,
        # mass-sized components and overlap with a target
        # all stay in the donor, named by omission.
        _targets = []
        _limb_names = {r["name"]
                       for r in summary["limb_split"]}
        for _name in [r["name"] for r in summary["created"]
                      if r["name"] not in _limb_names] \
                + [r["name"] for r in summary["reunified"]]:
            if _name in [t[0] for t in _targets] \
                    or len(records.get(_name, [])) != 1:
                continue
            _plate = np.array(Image.open(os.path.join(
                result_dir, records[_name][0]["file"])
            ).convert("RGBA"))
            _targets.append((_name, _plate,
                             _plate[..., 3] > CLAIM_ALPHA,
                             False))
        # Pre-existing garment piece sections (cycle
        # 5372): cut in an earlier stage/apply, so they
        # are neither created nor reunified here, yet the
        # donor's leftover outline/cuff detail borders
        # only them.  Colour-guarded below; the base
        # garment plate is never a leftover target.
        for _name, _recs in records.items():
            if _name in [t[0] for t in _targets] \
                    or len(_recs) != 1 \
                    or " piece " not in _name \
                    or _family(parse_layer_name(_name)
                               ["base"]) \
                        not in GARMENT_FAMILIES:
                continue
            _plate = np.array(Image.open(os.path.join(
                result_dir, _recs[0]["file"])
            ).convert("RGBA"))
            if (_plate[..., 3] > CLAIM_ALPHA).any():
                _targets.append((_name, _plate,
                                 _plate[..., 3]
                                 > CLAIM_ALPHA, True))
        if _targets:
            from scipy import ndimage as _ndi2
            # Donors: cut in this apply, plus donors a
            # pre-existing target was recorded cut from
            # (split_from_all) -- their leftover detail
            # was left by that earlier cut.
            _donor_rows = [r for r in applied_rows
                           if r.get("cut_px")]
            _recorded = set()
            for _name, _p, _c, _pre in _targets:
                if not _pre:
                    continue
                _rec = records[_name][0]
                _recorded.update(
                    _rec.get("split_from_all") or [])
                if _rec.get("split_from"):
                    _recorded.add(_rec["split_from"])
            for row in rows:
                if row["name"] in _recorded and row["name"] \
                        not in [r["name"]
                                for r in _donor_rows] \
                        and len(records.get(row["name"],
                                            [])) == 1:
                    _donor_rows.append(row)
            for row in _donor_rows:
                _dpath = os.path.join(
                    result_dir, records[row["name"]][0]["file"])
                _donor = np.array(Image.open(_dpath)
                                  .convert("RGBA"))
                _claim = _donor[..., 3] > CLAIM_ALPHA
                if not _claim.any():
                    continue
                _lab, _n = _ndi2.label(
                    _claim, structure=np.ones((3, 3)))
                _sizes = np.bincount(_lab.ravel())
                if len(_sizes) < 3:
                    continue
                _main = int(np.argmax(_sizes[1:])) + 1
                _own = _median_colour(_donor, _lab == _main)
                _cap = max(50, int(LEFTOVER_MAX_FRAC
                                   * row["claimed_px"]))
                _moved = {}
                for _i in range(1, len(_sizes)):
                    if _i == _main or not (
                            LEFTOVER_MIN_PX <= _sizes[_i]
                            <= _cap):
                        continue
                    _comp = _lab == _i
                    _med0 = _median_colour(_donor, _comp)
                    _dist_own = float(np.linalg.norm(
                        _med0 - _own))
                    # A neutral light cuff sits within
                    # FAR_FROM_DONOR of skin (John's cuff
                    # median (179,178,186) is ~69 from the
                    # thigh skin) but its channel spread
                    # is far below skin's hue spread;
                    # skin masses themselves stay.
                    _cuff0 = float(_med0.min()) \
                        >= LEFTOVER_CUFF_MIN_CHANNEL \
                        and float(_med0.max() - _med0.min()) \
                        <= LEFTOVER_CUFF_MAX_SPREAD \
                        and _dist_own > 30.0
                    if _dist_own <= FAR_FROM_DONOR \
                            and not _cuff0:
                        continue
                    _dil = _ndi2.binary_dilation(
                        _comp, np.ones((3, 3)))
                    _touch = {}
                    for _name, _plate, _tclaim, _pre \
                            in _targets:
                        if _name == row["name"] \
                                or _tclaim.shape != _comp.shape \
                                or (_comp & _tclaim).any():
                            continue
                        _t = int((_dil & _tclaim).sum())
                        if _t:
                            _touch[_name] = _t
                    if not _touch:
                        continue
                    _best, _bt = max(_touch.items(),
                                     key=lambda kv: kv[1])
                    if _bt < LEFTOVER_MIN_TOUCH_PX or _bt \
                            < LEFTOVER_MIN_TOUCH_SHARE \
                            * sum(_touch.values()):
                        continue
                    _plate, _bclaim, _bpre = next(
                        (p, c, pre)
                        for n, p, c, pre in _targets
                        if n == _best)
                    if _bpre:
                        # Earlier-stage section (cycle
                        # 5372): only a donor cut for this
                        # section, or cut in this apply,
                        # and only garment-plausible
                        # colour -- near the section
                        # median, dark outline, or neutral
                        # light cuff.
                        _rec = records[_best][0]
                        _from = set(
                            _rec.get("split_from_all")
                            or [])
                        if _rec.get("split_from"):
                            _from.add(_rec["split_from"])
                        if row["name"] not in _from and not \
                                row.get("cut_px"):
                            continue
                        _med = _median_colour(_donor, _comp)
                        _near = float(np.linalg.norm(
                            _med - _median_colour(
                                _plate, _bclaim))) \
                            <= LEFTOVER_EXISTING_MAX_COLOUR_DIST
                        _outline = float(_med.max()) \
                            <= LEFTOVER_OUTLINE_MAX_CHANNEL
                        _cuff = float(_med.min()) \
                            >= LEFTOVER_CUFF_MIN_CHANNEL \
                            and float(_med.max()
                                      - _med.min()) \
                            <= LEFTOVER_CUFF_MAX_SPREAD
                        if not (_near or _outline or _cuff):
                            continue
                    _plate[_comp] = _donor[_comp]
                    _donor[_comp] = 0
                    _agg = _moved.setdefault(
                        _best, {"px": 0, "components": 0})
                    _agg["px"] += int(_sizes[_i])
                    _agg["components"] += 1
                if not _moved:
                    continue
                Image.fromarray(_donor).save(_dpath)
                if row["name"] not in summary["changed"]:
                    summary["changed"].append(row["name"])
                for _name, _agg in sorted(_moved.items()):
                    _plate = next(
                        p for n, p, _c, _pre in _targets
                        if n == _name)
                    Image.fromarray(_plate).save(os.path.join(
                        result_dir, records[_name][0]["file"]))
                    if _name not in summary["changed"]:
                        summary["changed"].append(_name)
                    summary["carved_px"] += _agg["px"]
                    summary["added_px"] += _agg["px"]
                    summary["leftover_rehomed"].append({
                        "donor": row["name"],
                        "target": _name,
                        "px": _agg["px"],
                        "components": _agg["components"]})
                    records[_name][0].setdefault(
                        "leftover_rehome", []).append({
                            "donor": row["name"],
                            "px": _agg["px"],
                            "components": _agg["components"],
                            "note": (
                                "garment line art/trim left "
                                "in the skin donor by the "
                                "cut; joined the garment "
                                "section it borders "
                                "(cycle 5369)")})
                    summary["defects"].append(
                        f"{_name}: {_agg['px']}px of garment "
                        f"line art/trim in "
                        f"{_agg['components']} component(s) "
                        f"left in {row['name']} by the cut "
                        "joined this section; skin masses "
                        "stay in the donor")
        # Accent trim to a section cut/reunified in this
        # apply (cycle 5370): the judge recorded saturated
        # trim candidates that bordered no existing garment
        # section because the garment they belong to was
        # still inside the donor (John's bow tails against
        # the jacket torso in leg-l).  Now that the cut has
        # created/reunified that section, a candidate
        # bordering one such garment section dominantly
        # with zero overlap joins it; ambiguous or
        # borderless candidates stay in the donor.
        _trim_targets = []
        for _name in [r["name"] for r in summary["created"]] \
                + [r["name"] for r in summary["reunified"]]:
            if _name in [t[0] for t in _trim_targets] \
                    or len(records.get(_name, [])) != 1 \
                    or _family(parse_layer_name(_name)
                               ["base"]) \
                        not in GARMENT_FAMILIES:
                continue
            _plate = np.array(Image.open(os.path.join(
                result_dir, records[_name][0]["file"])
            ).convert("RGBA"))
            _trim_targets.append(
                [_name, _plate,
                 _plate[..., 3] > CLAIM_ALPHA])
        if _trim_targets:
            from scipy import ndimage as _ndi3
            for row in applied_rows:
                _cands = [c for c in row["clusters"]
                          if c.get("trim_candidate")]
                if not _cands:
                    continue
                _dpath = os.path.join(
                    result_dir,
                    records[row["name"]][0]["file"])
                _donor = np.array(Image.open(_dpath)
                                  .convert("RGBA"))
                _dclaim = _donor[..., 3] > CLAIM_ALPHA
                _moved_any = False
                for c in _cands:
                    try:
                        _trim = np.array(Image.open(
                            os.path.join(
                                judge_dir, "trim",
                                c["trim_file"])
                        ).convert("RGBA"))
                    except Exception:  # noqa: BLE001
                        continue
                    _mask = _trim[..., 3] > CLAIM_ALPHA
                    if int(_mask.sum()) != c["px"] \
                            or _mask.shape != _dclaim.shape \
                            or (_mask & ~_dclaim).any():
                        continue
                    _dil = _ndi3.binary_dilation(
                        _mask, np.ones((3, 3))) & ~_mask
                    _touch = {}
                    for _name, _plate, _tclaim \
                            in _trim_targets:
                        if _name == row["name"] \
                                or _tclaim.shape \
                                    != _mask.shape \
                                or (_mask & _tclaim).any():
                            continue
                        _t = int((_dil & _tclaim).sum())
                        if _t:
                            _touch[_name] = _t
                    if not _touch:
                        continue
                    _best, _bt = max(
                        _touch.items(),
                        key=lambda kv: kv[1])
                    if _bt < TRIM_MIN_TOUCH_PX or _bt \
                            < TRIM_MIN_TOUCH_SHARE \
                            * sum(_touch.values()):
                        continue
                    _target = next(
                        t for t in _trim_targets
                        if t[0] == _best)
                    _target[1][_mask] = _donor[_mask]
                    _target[2] = \
                        _target[1][..., 3] > CLAIM_ALPHA
                    _donor[_mask] = 0
                    _dclaim = _donor[..., 3] > CLAIM_ALPHA
                    _moved_any = True
                    summary["carved_px"] += c["px"]
                    summary["added_px"] += c["px"]
                    summary["unresolved_px"] -= c["px"]
                    summary["trim_rehomed"].append({
                        "donor": row["name"],
                        "target": _best,
                        "px": c["px"], "touch_px": _bt})
                    records[_best][0].setdefault(
                        "trim_rehome", []).append({
                            "donor": row["name"],
                            "px": c["px"],
                            "touch_px": _bt,
                            "note": (
                                "saturated accent trim "
                                "fused with skin; joined "
                                "the garment section cut/"
                                "reunified in this apply "
                                "that it borders "
                                "(cycle 5370)")})
                    summary["defects"].append(
                        f"{_best}: {c['px']}px of "
                        "saturated accent trim fused in "
                        f"{row['name']} joined this "
                        "garment section (touching "
                        f"{_bt}px); skin masses stay "
                        "in the donor")
                    if _best not in summary["changed"]:
                        summary["changed"].append(_best)
                if _moved_any:
                    Image.fromarray(_donor).save(_dpath)
                    if row["name"] not in \
                            summary["changed"]:
                        summary["changed"].append(
                            row["name"])
            for _name, _plate, _tclaim in _trim_targets:
                if _name in summary["changed"]:
                    Image.fromarray(_plate).save(
                        os.path.join(
                            result_dir,
                            records[_name][0]["file"]))
        # A hair-debris donor emptied whole (cycle 5375:
        # John's base topwear was strand debris, the
        # jacket is topwear piece 01) ships no empty
        # section: its record and composite slot are
        # removed, named in the summary, so split can
        # drop it from its in-memory manifest too.
        for row in applied_rows:
            if row.get("hair_debris_px") \
                    and row["hair_debris_px"] \
                        == row["claimed_px"] \
                    and row["carved_px"] \
                        == row["claimed_px"]:
                removed_rec = records[row["name"]][0]
                manifest["layers"] = [
                    l for l in manifest["layers"]
                    if l.get("name") != row["name"]]
                # Rig children of the debris donor (John's
                # legs and jacket piece parent to topwear)
                # reparent to the largest remaining
                # same-family section -- the real garment
                # -- else the removed layer's own parent,
                # never left dangling.
                reparented = {}
                for l in manifest["layers"]:
                    if l.get("parent") != row["name"]:
                        continue
                    cands = []
                    for o in manifest["layers"]:
                        if o.get("name") == l.get("name"):
                            continue
                        parsed = parse_layer_name(
                            o.get("name", ""))
                        if parsed is None or _family(
                                parsed["base"]) \
                                != _family(parse_layer_name(
                                    row["name"])["base"]):
                            continue
                        try:
                            plate = np.array(Image.open(
                                os.path.join(
                                    result_dir,
                                    o["file"])).convert(
                                        "RGBA"))
                            cands.append((
                                int((plate[..., 3]
                                     > CLAIM_ALPHA).sum()),
                                o["name"]))
                        except Exception:
                            continue
                    new_parent = max(cands)[1] if cands \
                        else removed_rec.get("parent")
                    if new_parent:
                        l["parent"] = new_parent
                    else:
                        l.pop("parent", None)
                    reparented[l["name"]] = new_parent
                if isinstance(
                        manifest.get("composite_order"),
                        list):
                    manifest["composite_order"] = [
                        n for n in
                        manifest["composite_order"]
                        if n != row["name"]]
                if row["name"] in summary["changed"]:
                    summary["changed"].remove(row["name"])
                summary["removed"].append({
                    "name": row["name"],
                    "px": row["claimed_px"],
                    "reparented": reparented,
                    "note": ("hair strand debris labelled "
                             "as a garment, emptied whole; "
                             "section removed, garment "
                             "piece section remains "
                             "(cycle 5375)")})
                summary["defects"].append(
                    f"{row['name']}: {row['claimed_px']}px "
                    "of hair strand debris emptied this "
                    "donor whole; the empty section is "
                    "removed, not shipped")
        summary["changed"].sort()
        # The shipped manifest must describe the shipped
        # files (mirror of debris 5301): recompute
        # pixels/bbox for every changed layer, write
        # manifest.json back, and return the refreshed
        # records so split can sync its in-memory manifest.
        summary["records"] = {}
        for name in summary["changed"]:
            record = records[name][0]
            plate = np.array(Image.open(os.path.join(
                result_dir, record["file"])).convert("RGBA"))
            claimed = plate[..., 3] > CLAIM_ALPHA
            ys, xs = np.nonzero(claimed)
            record["pixels"] = int(claimed.sum())
            record["bbox"] = (
                [int(xs.min()), int(ys.min()),
                 int(xs.max()) + 1, int(ys.max()) + 1]
                if len(xs) else None)
            # A cut/carve can leave the stored pivot
            # outside what remains (neck-clean 5354
            # precedent); re-anchor on the centroid.
            pivot = record.get("pivot")
            if len(xs) and not (
                    isinstance(pivot, (list, tuple))
                    and len(pivot) == 2
                    and all(isinstance(v, (int, float))
                            and not isinstance(v, bool)
                            for v in pivot)
                    and record["bbox"][0] <= pivot[0]
                    < record["bbox"][2]
                    and record["bbox"][1] <= pivot[1]
                    < record["bbox"][3]):
                record["pivot"] = [float(xs.mean()),
                                   float(ys.mean())]
            summary["records"][name] = {
                "pixels": record["pixels"],
                "bbox": record["bbox"],
                "pivot": record.get("pivot")}
            # Cross-stage reunification provenance (cycle
            # 5366) rides the record sync so split's
            # in-memory manifest dump cannot drop it.
            for _key in ("reunified_cut", "split_from_all",
                         "leftover_rehome", "trim_rehome",
                         "cuff_rehome",
                         "hair_debris_rehome",
                         "column_rehome"):
                if record.get(_key):
                    summary["records"][name][_key] = \
                        record[_key]
        with open(os.path.join(result_dir, "manifest.json"),
                  "w") as f:
            json.dump(manifest, f, indent=2)
        summary["applied"] = True
        return summary
    finally:
        if own_tmp:
            shutil.rmtree(judge_dir, ignore_errors=True)
