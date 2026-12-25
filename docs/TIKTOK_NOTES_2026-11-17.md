# TikTok technique notes — 2026-11-17

Three videos John sent on 2026-11-17, watched in full locally (frames +
transcript/on-screen text) as source material for AMVCharSplit's
splitting, completion, and AE rigging design.

*Method note:* the watch skill's yt-dlp could not fetch TikTok from this
box (its bundled CA store rejects the egress proxy's certificate chain),
so each video was downloaded as a file over verified TLS and watched
from the local file with the local engine. Nothing was uploaded.
Video 1 has speech (WhisperX transcript); videos 2 and 3 have no speech —
their teaching is in on-screen text, quoted below.

---

## 1. mattxs21 — manga animation tutorial (Photopea → After Effects)

- **Link:** https://www.tiktok.com/t/ZPNJYYsoJ/ →
  https://www.tiktok.com/@mattxs21/video/7562700231964445974
- **Creator:** mattxs21. Duration 3:10. Description: "manga animation
  tutorial … #ae #manga #manganimation #tutorials". He narrates through
  a voice changer. Source art: a black-and-white Chainsaw Man panel
  (Makima, side profile).

### Workflow shown

1. **Cutout in Photopea** (browser Photoshop clone; the file tab reads
   "Chainsawman"): open the panel, select the character, **Select →
   Inverse**, delete the background (00:00–00:15).
2. **Separate the body into hair, eyes, and mouth** as individual pieces
   (00:15–00:31).
3. **Redraw the hair:** colour-pick the hair colour and paint the hair
   area in — "you can either copy the texture or draw over it" — so the
   hair piece is a complete filled shape, not just the visible strokes
   (00:31–00:45).
4. **Move everything into After Effects** (00:45–01:00).
5. **Blink rig (the centrepiece, ~01:00–02:00):**
   - Crop out the eye; double-click into the layer and use the **Brush
     tool + colour picker to paint in the eyelid area behind/around the
     eye** (he corrects himself mid-sentence: paint the eye area, not
     just the lid).
   - **Crop out the bottom of the eye and the top of the eye as separate
     pieces** (upper/lower lid pieces).
   - Apply the **Puppet tool** to the eye layer — the timeline shows
     Deform → Puppet Pin 4 / 5 / 6 with position values and keyframes,
     pins laid along the eyelid so it can bend shut.
   - Shape the **easing graph** so the blink looks smooth ("you need an
     easing graph to make it look superior"), then **copy the keyframes**
     to reuse the blink instead of re-keyframing it.
6. **Back-of-hair plate (~02:03):** "crop out the back of the hair so
   that when the actual hair pieces are moving, you don't see the bald
   head" — a filled back-hair layer sits behind the moving front strands.
7. **Hair strand animation (~02:03–03:09):** he demos one strand:
   - **Puppet pins at the root of the hair, in the middle, and at the
     tip** (3-pin strand).
   - **Anchor point placed at the neck**, so the hair/head turns around
     the neck rather than its own centre.
   - Keyframes: one keyframe bent slightly, the next keyframe bends back
     up (bend-and-return sway, keyframed by hand).
   - The hair piece is also shown inside a pre-comp with a path outline
     drawn around the hair silhouette.
8. Ends with a "byee :p" card. **No export/render settings are shown.**

### Not in this video
No Auto Sway or any physics script (all sway is hand-keyframed puppet
pins), no depth maps/parallax, no parenting hierarchy shown beyond
pieces in comps.

---

## 2. ukekimdokja — "how to separate layers for tweens" (ibisPaint)

- **Link:** https://www.tiktok.com/t/ZPNJYAkQC/ →
  https://www.tiktok.com/@ukekimdokja/video/7664183033225841941
- **Creator:** ukekimdokja. Duration 2:09. A reply to a comment asking
  for a tutorial; description notes he goes fast and suggests watching
  at 0.5×. Hashtags: #alightmotiontutorial #tween — the separation is
  prep for tweening in Alight Motion, but **the video itself only shows
  the layer-separation prep, all in ibisPaint** (mobile UI in Russian).
  No speech; all instruction is on-screen text. Source art: a coloured
  manhwa-style character with sunglasses.

### Workflow shown (all quotes are the video's on-screen text)

1. **Background removal:** "using tgat tool, clear the bg from the
   character. don't go too much into the details since they won't be
   much visible anyw[ay]" — erase the background off the character, and
   deliberately under-detail areas that will stay hidden.
2. **Duplicate-the-piece method:** "go to the layer w the character and
   duplicate the piece u want to tween (ex: hand)" — each movable part
   is a selection duplicated onto its own layer.
3. **Heal the donor layer:** "go back to the og layer and clear it from
   the uh detail u just copied. fill in the missing spot with similar
   color" — erase the part from the original layer and flat-fill the
   hole with a similar colour (manual completion/redraw).
4. **Hair:** "select and duplicate the hair" onto its own layer.
5. **Back strands:** "these hair strands come from behind the character,
   duplicate the layer and move it behind chara sprite" — strands that
   originate behind the body get their own layer placed *behind* the
   character sprite (z-order is part of the split).
6. "go to the main layer and erase the strands" — remove the duplicated
   strands from the base layer so nothing double-draws.
7. **Granularity is optional:** "repeat the process w other strands.
   separating every single strand is optional. u can group them into
   one big chunk" — per-strand layers or one grouped chunk are both
   acceptable; group when fine control isn't needed.
8. **Eyelid sizing rule (for blink tweens):** "make sure to make enough
   space so that the eyelid would cover the eyeball entirely or half
   (depends on whether or not u want to also add lower eyelid)".
   "repeat the process w lower eyelid (opt)".
9. **Over-fill the base under the lids:** "cover up the eyelids w
   similar color,, I prefer to also go bit over w the white part since
   some of the graphs require more movement.." — on the base layer,
   paint over where the lids were, extending the fill slightly over the
   eye white, so graph-driven (eased) motion has headroom and never
   exposes an unpainted edge.
10. Final stack: many thin single-part layers (numbered layers in
    ibisPaint), each part isolated, ready to export for tweening.

### Not in this video
The actual Alight Motion tweening (keyframe graphs are only referred
to, in step 9), no physics, no rigging hierarchy beyond layer order.

---

## 3. ayatobct — "How to animate MMV in After Effects"

- **Link:** https://www.tiktok.com/t/ZPNJYUfp9/ →
  https://www.tiktok.com/@ayatobct/video/7686541414016093461
- **Creator:** ayatobct. Duration 5:24. Description: "How to animate
  MMV in After Effects #mmv #aftereffects #manga #mangaedit
  #mangaanimation". No audio track at all — instruction is burned-in
  captions over a fast screen recording (captions quoted where legible;
  the recording moves quickly, so a few sentence fragments were only
  partly readable and are marked as such).

### Workflow shown

1. **Import a layered PSD:** "…[PS]D file if you're using Photoshop"
   (caption partly cut) — the manga panel arrives in AE as a Photoshop
   file with its layers.
2. **Organise before animating:** "ORGANISE THEM BY NAME AND MARK
   [them]" — rename and label/colour-mark the imported layers, then
   **pre-compose** related layers (the Pre-compose dialog is shown).
3. **Pupils as separate layers:** "TO ANIMATE THE PUPILS, I'LL USE …"
   (method name not legible in the sampled frames). Both pupils sit on
   transparency as their own layers with their **anchor points centred
   on the pupil**, positioned so they move inside the eye area —
   "…[I] WANT IN THIS AREA."
4. **Blink:** a second example character is used to demo it — "WE'RE
   GOING TO MAKE IT BLINK." The timeline shows **rows of keyframes set
   at the same frames (~10f–14f) across ~7 layers at once**, and "I SET
   THE KEYFRAMES AND USE …" (rest of the sentence not legible).
5. **Hair in its own pre-comp:** a comp/layer named **"Hairs Front"**
   is shown; front-hair pieces (screentone texture preserved) are
   separate layers on transparency.
6. **3D layers for depth:** a hand layer is shown with the **3D axis
   gizmo and "Draft 3D" active**, rotated in 3D space — body parts are
   placed as 3D layers so the camera/parts can move with parallax-style
   depth rather than flat 2D slides.
7. **Light overlays + grading:** the finished shots use strong colour
   grading (orange/green washes) and **purple/pink light-leak overlay
   layers** over the character comp; a caption fragment discusses the
   lighter tones ("AS MUCH AS THE LIGHTER ONES").
8. **Outro (~04:45–05:24):** talking-head segment — "IT COVERS AFTER
   EFFECTS CC", "BUT THIS IS MY FIRST TIME", "I'M ALL EARS. I
   APOLOGIZE IF … I'LL FIX THAT IN THE NEXT ONES. SEE YOU NEXT TIME
   GUYS." **No export/render settings are shown.**

### Not in this video
No named third-party scripts/plugins were legible in the frames
sampled; no Auto Sway, no depth-map effect — depth comes from real 3D
layers. No explicit redraw/inpaint step is shown (the PSD arrives
already layered).

---

## Applicable to AMVCharSplit

Confirmations of choices AMVCharSplit already makes, from three
independent practitioners:

- **Back-hair plate is mandatory, not optional.** Video 1 states it
  verbatim: separate the back of the hair so moving strands never show
  a bald head. Matches our `back hair` completed layer + `hair base`
  under strands — and video 2 adds the z-order half: back strands get
  their own layer placed *behind* the body sprite.
- **Duplicate-and-heal is the manual version of our completion pass.**
  Video 2's method (duplicate the part out, erase it from the donor,
  flat-fill the hole with a similar colour) is exactly the
  cutout + completed-twin pattern — and its fill is a *flat similar
  colour*, supporting the v0.7 rule that large completion areas take
  flat palette fill rather than generative redraw.
- **Over-extend fills where motion will travel.** Video 2 paints the
  base *past* the eyelid area, over part of the eye white, "since some
  of the graphs require more movement" — the same reasoning as our
  underlap, and a concrete guideline: completion/underlap margins
  should be sized by expected motion range, not a fixed few px.
- **Eyelid geometry rule for blinks:** an upper-lid piece must be able
  to cover the whole eyeball (or half, if a lower lid exists). Worth
  encoding as a QA check on eyelid layers: lid height ≥ eyeball height
  for a full blink.
- **Blink = puppet-pin bend + easing graph + copied keyframes**
  (video 1) or matched keyframe sets across the eye layers (video 3).
  For the rig builder: a reusable blink is a *pin-bend on the lid
  pieces with an eased graph*, and the keyframes are meant to be
  copied — a "blink cycle" preset in the rig output would match how
  people actually work.
- **Pupil layers with centred anchors, constrained to the eye area**
  (video 3) — matches our full-circle iris design; the anchor point
  placement (centre of the pupil) is the detail that makes the motion
  read correctly.
- **Hair strand puppet layout: root / middle / tip pins** (video 1) —
  the same 3-point layout our PIN_MAP uses; and the **anchor point at
  the neck** for head/hair rotation is a rig default worth adopting
  for the HEAD group (rotation pivots at the neck, not the head
  centre).
- **Strand granularity should be a choice, not a fixed output**
  (video 2): per-strand layers *or* one grouped chunk. Supports a
  "group strands" option next to Cut hair in the panel.
- **Layer organisation is a feature:** named, colour-marked layers and
  pre-comps per part group ("Hairs Front") are how video 3 keeps an
  MMV project workable — AMVCharSplit already names layers; adding
  AE label colours + automatic pre-comp grouping by part family in the
  comp builder would match practitioner expectations.
- **Depth via 3D layers:** video 3 puts parts on 3D layers (Draft 3D)
  for parallax instead of using depth maps. A cheap rig-builder extra:
  optionally enable 3D on layers with a small z-offset ladder by part
  depth (back hair < body < front hair) so a camera move gets instant
  parallax.
- **Finishing look is overlays + grade, not more geometry:** light-leak
  overlays and a strong grade are the last step in video 3's MMV
  shots — out of scope for the splitter itself, but a natural
  "finishing" preset for the AE side later.
- **Prep effort rule (video 2):** "don't go too much into the details
  since they won't be much visible anyway" — hidden-area completion
  only needs to be good where motion can expose it; another argument
  for flat fills in deep completion areas.
