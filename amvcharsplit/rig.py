"""AMVCharSplit rig generation.

Turns a split result (manifest.json) into a rig specification
(rig.json) that the After Effects rig builder
(AE/AMVCharSplit_Rig.jsx) consumes:

- a bone hierarchy of nulls (ROOT -> TORSO -> NECK -> HEAD, plus
  shoulder/elbow/wrist and hip/knee/ankle chains) placed from the
  parts' own geometry,
- two-bone IK for arms and legs, solved in world space by rotation
  expressions on the bones, driven by controller nulls,
- hair physics: every strand / hair mass gets a rotation expression
  implementing a damped spring driven by the HEAD bone's motion
  (angular velocity fling + tilt lean + a whisper of idle sway), so
  moving the head makes the hair wave on its own,
- verlet baking: `verlet_bake` runs the same single-driver motion
  through a true verlet chain (root segment driven by the head
  angle, the rest hanging under gravity + wind with distance
  constraints) and returns per-frame rotation keyframes, which
  `verlet_keyframes_jsx` writes as an ExtendScript bake pass for
  final renders. AE expressions are stateless, so the live analytic
  spring stays for interactive posing and the bake is for finals
  (PLAN_v08 Step 4).
- puppet-pin specs for the single-layer limbs and the garment hem:
  Adobe never exposed pin *creation* to scripting (pins added via
  the property API come out disabled -- the mesh only exists after
  a human clicks with the Puppet Pin tool), so the rig builder
  draws guide markers at the exact pin positions; once the pins are
  placed and named, re-running the builder in attach mode wires
  each pin's Position expression to the IK joints / weighted bone
  blends ("weights": a pin follows several bones in proportion).

Everything derivable is computed here, in Python, so the JSX stays
a dumb, auditable builder: positions, lengths, bend signs and the
full expression texts are all baked into rig.json.
"""
import json
import math
import os

import numpy as np

from .taxonomy import parse_layer_name, resolve_reference

RIG_VERSION = "0.5.2"

# E's Char Rig wind presets (reboot plan research verdicts 3-4:
# CTRL wind direction/strength/gust/turbulence/seed + presets
# Still/Soft/Normal/Windy/Storm; SwayControl amplitude/frequency/
# delay sliders). A preset only sets CTRL_MASTER slider values --
# direction and seed stay the animator's manual override, and the
# live spring / verlet bake read the same numbers, so a preset is
# reproducible from rig.json alone. Values are slider units
# (strength/gust/turbulence 0..100, Master Amp 100 = neutral).
WIND_PRESETS = {
    "Still": {"Wind Strength": 0, "Wind Gust": 0,
              "Wind Turbulence": 0, "Master Amp": 100},
    "Soft": {"Wind Strength": 20, "Wind Gust": 15,
             "Wind Turbulence": 10, "Master Amp": 100},
    "Normal": {"Wind Strength": 40, "Wind Gust": 25,
               "Wind Turbulence": 25, "Master Amp": 100},
    "Windy": {"Wind Strength": 70, "Wind Gust": 45,
              "Wind Turbulence": 50, "Master Amp": 110},
    "Storm": {"Wind Strength": 100, "Wind Gust": 70,
              "Wind Turbulence": 85, "Master Amp": 125},
}


def apply_wind_preset(controls, name):
    """Return a copy of a rig controls list with preset `name`'s
    slider values applied. Unknown preset, or a preset control
    missing from the list, raises ValueError -- a preset that
    silently half-applies would bake different hair than the
    panel promised. Direction/seed are never touched (manual
    override wins over the preset)."""
    if name not in WIND_PRESETS:
        raise ValueError(
            f"unknown wind preset {name!r}; choose from "
            + ", ".join(WIND_PRESETS))
    preset = WIND_PRESETS[name]
    out, seen = [], set()
    for spec in controls:
        spec = dict(spec)
        if spec.get("name") in preset:
            spec["value"] = preset[spec["name"]]
            seen.add(spec["name"])
        out.append(spec)
    missing = sorted(set(preset) - seen)
    if missing:
        raise ValueError(
            f"wind preset {name!r} needs control(s) {missing} "
            "which this rig does not carry")
    return out


def _wind_turbulence_noise(t, seed, phase):
    """Deterministic seeded turbulence in [-1, 1]: two incommensurate
    sines whose phases derive from the seed, so the same seed
    replays the same flutter in the live expression and the bake
    (no wiggle(), no Math.random). Mirrored term-for-term in
    _spring_expr."""
    return (math.sin(t * 2.3 + seed * 1.7 + phase)
            + 0.5 * math.sin(t * 5.1 + seed * 3.1 + phase)) / 1.5


def _section_problem(rec):
    """Why a layer record is not its own section, or None.

    Strict QA gate 10's test (cycle 5276), mirrored from the
    stored-output diff (5278): the name resolves to no taxonomy
    class (retrying past a ``view N`` sheet label, as gate 10
    does), or the record is a combine of several constituents /
    kind ``combined`` without a single constituent.  A
    single-constituent combine is a rename, not a join, and
    stays clean."""
    name = rec.get("name")
    parsed = parse_layer_name(name) if isinstance(name, str) \
        else {"base": None}
    if parsed["base"] is None and isinstance(name, str):
        parts = name.split(" ", 2)
        if len(parts) == 3 and parts[0].lower() == "view" \
                and parts[1].isdigit():
            retry = parse_layer_name(parts[2])
            if retry["base"] is not None:
                parsed = retry
    constituents = rec.get("combined_from")
    joined = (isinstance(constituents, list)
              and len({repr(c) for c in constituents}) > 1) \
        or (rec.get("kind") == "combined"
            and not (isinstance(constituents, list)
                     and len(constituents) == 1))
    why = []
    if parsed["base"] is None:
        why.append("unknown section (combined/lookalike name, "
                   "pixels unaccounted)")
    if joined:
        src = (f" of {constituents}"
               if isinstance(constituents, list) and constituents
               else "")
        why.append(f"combined layer{src} -- a joined piece, "
                   f"not its own section")
    return "; ".join(why) or None


def _pt(v):
    return [float(v[0]), float(v[1])]


def _sub(a, b):
    return [a[0] - b[0], a[1] - b[1]]


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _bbox_c(bb):
    return [(bb[0] + bb[2]) / 2.0, (bb[1] + bb[3]) / 2.0]


# ---------------------------------------------------------------------
# Expression builders. AE expressions are JavaScript; angles come out
# of atan2 in the y-down screen plane, which matches AE's clockwise
# positive rotation, so radians convert straight to degrees.
# ---------------------------------------------------------------------

def _ik_upper_expr(chain):
    """Rotation expression for a shoulder / hip bone."""
    s = chain["bend"]
    a, b = chain["lengths"]
    chk = "IK Arms" if chain["kind"] == "arm" else "IK Legs"
    return (
        "// AMVCharSplit two-bone IK (upper) -- chain %(name)s\n"
        "var on = thisComp.layer(\"CTRL_MASTER\")"
        ".effect(\"%(chk)s\")(\"Checkbox\");\n"
        "if (!on) { value; } else {\n"
        "  var S = thisLayer.toWorld([0, 0]);\n"
        "  var T = thisComp.layer(\"%(ctrl)s\").toWorld([0, 0]);\n"
        "  var pa = 0;\n"
        "  if (thisLayer.parent) {\n"
        "    var p0 = thisLayer.parent.toWorld([0, 0]);\n"
        "    var p1 = thisLayer.parent.toWorld([100, 0]);\n"
        "    pa = Math.atan2(p1[1] - p0[1], p1[0] - p0[0]);\n"
        "  }\n"
        "  var dx = T[0] - S[0], dy = T[1] - S[1];\n"
        "  var d = Math.sqrt(dx * dx + dy * dy);\n"
        "  var a = %(a)s, b = %(b)s;\n"
        "  d = Math.max(Math.abs(a - b) + 0.01,"
        " Math.min(a + b - 0.01, d));\n"
        "  var phi = Math.atan2(dy, dx);\n"
        "  var alpha = Math.acos((a * a + d * d - b * b) / (2 * a * d));\n"
        "  radiansToDegrees(phi - %(s)s * alpha - pa);\n"
        "}"
    ) % {"name": chain["name"], "chk": chk, "ctrl": chain["ctrl"],
         "a": a, "b": b, "s": s}


def _ik_lower_expr(chain):
    """Rotation expression for an elbow / knee bone."""
    s = chain["bend"]
    a, b = chain["lengths"]
    chk = "IK Arms" if chain["kind"] == "arm" else "IK Legs"
    return (
        "// AMVCharSplit two-bone IK (lower) -- chain %(name)s\n"
        "var on = thisComp.layer(\"CTRL_MASTER\")"
        ".effect(\"%(chk)s\")(\"Checkbox\");\n"
        "if (!on) { value; } else {\n"
        "  var S = thisComp.layer(\"%(upper)s\").toWorld([0, 0]);\n"
        "  var T = thisComp.layer(\"%(ctrl)s\").toWorld([0, 0]);\n"
        "  var dx = T[0] - S[0], dy = T[1] - S[1];\n"
        "  var d = Math.sqrt(dx * dx + dy * dy);\n"
        "  var a = %(a)s, b = %(b)s;\n"
        "  d = Math.max(Math.abs(a - b) + 0.01,"
        " Math.min(a + b - 0.01, d));\n"
        "  var beta = Math.acos((a * a + b * b - d * d) / (2 * a * b));\n"
        "  radiansToDegrees(%(s)s * (Math.PI - beta));\n"
        "}"
    ) % {"name": chain["name"], "chk": chk, "ctrl": chain["ctrl"],
         "upper": chain["bones"][0], "a": a, "b": b, "s": s}


def _spring_expr(phys):
    """Hair follow-through: a damped spring on the layer's rotation,
    driven by the HEAD bone's angular velocity (fling), its tilt
    (gravity lean) and a touch of idle motion. Integrates frame by
    frame over a capped lookback window, Dan-Ebberts style.

    Step 4 single-driver pattern (PLAN_v08, AFP Hair Rig): strands
    differ only by phase lag and group gain, and one shared wind
    control pushes every hair the same way.
    - delay_frames: this strand samples the head angle DELAY frames
      late (wang(t - delay)), so strands cascade 0/1/2 frames apart
      down the stack instead of all flinging on the same frame.
    - group: the strand's gain group ("Front" / "Back" / "Strands");
      CTRL_MASTER carries one "Hair Gain <group>" slider per group,
      so a whole group is turned up or down in one action.
    - wind: the shared "Hair Wind" slider (0..100, 50 = calm) adds a
      constant lean of up to +/-0.5 rad to every strand's target,
      clamped with the rest of the target. Independent wiggle() is
      banned; the idle term stays a shared-frequency sine gated by
      the master Idle Sway slider.
    - master trims (E's Char Rig queue item 4, research verdicts
      3-4): "Master Amp" scales the whole spring+idle output above
      the per-group gains, "Master Freq" scales idle/gust/
      turbulence frequencies together, "Master Delay" adds whole
      frames to every strand's phase lag (clamped at 0, so a
      negative master can cancel the stagger but never sample the
      future). "Wind Turbulence" adds seeded deterministic flutter
      to the wind vector (seed = "Wind Seed", same noise the
      verlet bake replays); at the defaults (Amp/Freq 100, Delay
      0, Turbulence 0) the expression is behaviour-identical to
      the pre-master one."""
    return (
        "// AMVCharSplit hair physics -- damped spring driven by\n"
        "// BONE_HEAD. Move/rotate the head and this part waves.\n"
        "var C = thisComp.layer(\"CTRL_MASTER\");\n"
        "if (!C.effect(\"Hair Physics\")(\"Checkbox\")) { value; }"
        " else {\n"
        "  var amt = C.effect(\"Hair Sway\")(\"Slider\") / 100\n"
        "    * C.effect(\"Hair Gain %(group)s\")(\"Slider\") / 100\n"
        "    * C.effect(\"Master Amp\")(\"Slider\") / 100;\n"
        "  var freq = C.effect(\"Master Freq\")(\"Slider\") / 100;\n"
        "  var stiff = %(k)s * C.effect(\"Hair Stiffness\")"
        "(\"Slider\") / 100;\n"
        "  var damp = %(c)s;\n"
        "  var wind = (C.effect(\"Hair Wind\")(\"Slider\") - 50) / 50;\n"
        "  var wdir = degreesToRadians(C.effect(\"Wind Direction\")"
        "(\"Angle\"));\n"
        "  var wstr = C.effect(\"Wind Strength\")(\"Slider\") / 100;\n"
        "  var seed = C.effect(\"Wind Seed\")(\"Slider\");\n"
        "  var turb = C.effect(\"Wind Turbulence\")(\"Slider\") / 100\n"
        "    * (Math.sin(time * 2.3 * freq + seed * 1.7 + %(phase)s)\n"
        "      + 0.5 * Math.sin(time * 5.1 * freq + seed * 3.1"
        " + %(phase)s)) / 1.5;\n"
        "  var gust = 1 + C.effect(\"Wind Gust\")(\"Slider\") / 100\n"
        "    * Math.sin(time * 1.7 * freq + %(phase)s) + turb;\n"
        "  wind += wstr * Math.cos(wdir) * gust;\n"
        "  var head = thisComp.layer(\"BONE_HEAD\");\n"
        "  function wang(t) {\n"
        "    var p0 = head.toWorld([0, 0], t);\n"
        "    var p1 = head.toWorld([100, 0], t);\n"
        "    return Math.atan2(p1[1] - p0[1], p1[0] - p0[0]);\n"
        "  }\n"
        "  var dt = thisComp.frameDuration;\n"
        "  var delay = Math.max(0, %(delay)s\n"
        "    + C.effect(\"Master Delay\")(\"Slider\")) * dt;\n"
        "  var t0 = Math.max(inPoint, time - 4 - delay);\n"
        "  var e = 0, v = 0, prev = wang(t0 - delay);\n"
        "  for (var t = t0 + dt; t <= time; t += dt) {\n"
        "    var a = wang(t - delay);\n"
        "    var av = (a - prev) / dt;\n"
        "    var target = -av * %(gain)s + Math.sin(a) * %(lean)s\n"
        "      + wind * 0.5;\n"
        "    target = Math.max(-0.6, Math.min(0.6, target));\n"
        "    var acc = (target - e) * stiff - v * damp;\n"
        "    v += acc * dt; e += v * dt;\n"
        "    prev = a;\n"
        "  }\n"
        "  var idle = Math.sin(time * %(idle_f)s * freq + %(phase)s)"
        " * %(idle_a)s\n"
        "    * C.effect(\"Idle Sway\")(\"Slider\") / 100;\n"
        "  value + (radiansToDegrees(e) + idle) * amt;\n"
        "}"
    ) % {"k": phys["stiffness"], "c": phys["damping"],
         "gain": phys["gain"], "lean": phys["lean"],
         "idle_f": phys["idle_freq"], "phase": phys["phase"],
         "idle_a": phys["idle_amp"], "delay": phys["delay_frames"],
         "group": phys["group"]}


def _pin_joint_expr(bone):
    return (
        "// AMVCharSplit pin driver -- follows %(b)s\n"
        "thisLayer.fromComp(thisComp.layer(\"%(b)s\").toWorld([0, 0]));"
    ) % {"b": bone}


def _pin_blend_expr(influences, offset):
    lines = ["// AMVCharSplit pin driver -- weighted bone blend",
             "var p = [0, 0];"]
    for bone, w in influences:
        lines.append(
            "p = add(p, mul(thisComp.layer(\"%s\").toWorld([0, 0]), %s));"
            % (bone, w))
    lines.append("p = add(p, [%s, %s]);" % (offset[0], offset[1]))
    lines.append("thisLayer.fromComp(p);")
    return "\n".join(lines)


# ---------------------------------------------------------------------
# Verlet baking (PLAN_v08 Step 4). The live spring in _spring_expr is
# one damped oscillator per strand; the bake is a true chain: the
# root segment is driven by the head angle (the strand leaves the
# scalp along the head's local down direction) and the points below
# it hang under gravity + wind, integrated verlet-style with rigid
# segment lengths. A fast head turn whips the driven segment and
# the rest of the chain lags, overshoots and settles -- the fling
# the live spring approximates with -av * gain. Angles are in the
# y-down screen plane, clockwise-positive like AE rotation, measured
# from straight down, so 0 is the rest pose.
# ---------------------------------------------------------------------

def verlet_bake(head_angles, phys, fps=30, points=5, length=None,
                wind=0.0, idle_sway=0.5, gravity=2000.0,
                wind_turbulence=0.0, wind_seed=1,
                master_delay_frames=0):
    """Simulate one hair strand as a verlet chain over a head-angle
    series and return per-frame rotation keyframes.

    head_angles: head rotation (radians, clockwise-positive) per
      frame -- the single driver, the same wang(t) the live spring
      samples. One entry per frame; the bake has that many frames.
    phys: a phys_for dict (stiffness / damping / idle_* / length).
      damping sets the per-frame velocity retention
      exp(-damping * dt); idle_* adds the live expression's idle
      sway on top of the chain angle, scaled by idle_sway.
    points: chain points (root + points-1 free); >= 2.
    length: strand length in px; defaults to phys["length"] (the
      part's bbox height, set by phys_for) or 200.
    wind: -1..1, the shared Hair Wind slider as (slider - 50) / 50;
      0 is calm. The horizontal accel is wind * 0.55 * gravity, so
      full wind leans the free chain by ~atan(0.55) ~= 29 deg, the
      same scale as the live spring's +/-0.6 rad clamp.
    wind_turbulence / wind_seed: the CTRL_MASTER Wind Turbulence
      (0..100) and Wind Seed sliders; per frame the wind accel is
      scaled by 1 + turbulence/100 * seeded noise, the same noise
      the live expression adds to its gust factor, so preview and
      bake flutter alike. Turbulence on calm wind stays calm
      (it modulates the vector, never invents one).
    master_delay_frames: the Master Delay slider added to this
      strand's own delay_frames; the head series is sampled that
      many frames late (padded with the first angle), clamped at
      0 total like the expression.
    Returns {"angles_deg": [float per frame],
             "points": [[[x, y], ...] per frame], "fps": fps}.
    An empty head_angles gives an empty bake; the chain is
    deterministic -- the same inputs give the same angles."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    if points < 2:
        raise ValueError("verlet chain needs at least 2 points")
    if not -1.0 <= wind <= 1.0:
        raise ValueError("wind must be in [-1, 1]")
    if not 0.0 <= wind_turbulence <= 100.0:
        raise ValueError("wind_turbulence must be in [0, 100]")
    n = len(head_angles)
    if n == 0:
        return {"angles_deg": [], "points": [], "fps": fps}
    delay = max(0, int(phys.get("delay_frames", 0))
                + int(master_delay_frames))
    if delay:
        head_angles = ([head_angles[0]] * delay
                       + list(head_angles))[:n]
    total = float(length if length is not None
                 else phys.get("length", 200))
    if total <= 0:
        raise ValueError("strand length must be positive")
    seg = total / (points - 1)
    dt = 1.0 / float(fps)
    retain = math.exp(-float(phys.get("damping", 3.0)) * dt)
    idle_f = float(phys.get("idle_freq", 2.6))
    idle_a = float(phys.get("idle_amp", 0.0))
    phase = float(phys.get("phase", 0.0))

    a0 = float(head_angles[0])
    pos = [[seg * math.sin(a0) * i, seg * math.cos(a0) * i]
           for i in range(points)]
    prev = [list(p) for p in pos]
    angles, frames = [], []
    for f, a in enumerate(head_angles):
        a = float(a)
        gust = 1.0 + (wind_turbulence / 100.0) * _wind_turbulence_noise(
            f * dt, wind_seed, phase)
        acc_dt2 = [wind * gust * 0.55 * gravity * dt * dt,
                   gravity * dt * dt]
        old = [list(p) for p in pos]
        # verlet integrate the free points (2..N-1); point 0 is the
        # pinned pivot and point 1 is driven by the head angle.
        for i in range(2, points):
            pos[i] = [pos[i][0] + (pos[i][0] - prev[i][0]) * retain
                      + acc_dt2[0],
                      pos[i][1] + (pos[i][1] - prev[i][1]) * retain
                      + acc_dt2[1]]
        prev = old
        pos[0] = [0.0, 0.0]
        pos[1] = [seg * math.sin(a), seg * math.cos(a)]
        # distance constraints: segment 0-1 is exact by the drive,
        # so only segments from point 1 down are relaxed; point 1
        # stays driven, the free end takes the full correction.
        # Gauss-Seidel converges slowly on a coupled chain (one
        # pass leaves ~0.6 px on an 87 px segment), so relax until
        # the largest correction in a pass is negligible.
        for _ in range(20):
            worst = 0.0
            for i in range(1, points - 1):
                dx = pos[i + 1][0] - pos[i][0]
                dy = pos[i + 1][1] - pos[i][1]
                d = math.hypot(dx, dy)
                if d < 1e-9:
                    continue
                corr = (d - seg) / d
                worst = max(worst, abs(d - seg))
                if i == 1:
                    pos[i + 1][0] -= dx * corr
                    pos[i + 1][1] -= dy * corr
                else:
                    pos[i][0] += dx * corr * 0.5
                    pos[i][1] += dy * corr * 0.5
                    pos[i + 1][0] -= dx * corr * 0.5
                    pos[i + 1][1] -= dy * corr * 0.5
            if worst < 0.005:
                break
        tip = pos[-1]
        theta = math.degrees(math.atan2(tip[0], tip[1]))
        idle = idle_a * math.sin(idle_f * (f * dt) + phase) * idle_sway
        angles.append(round(theta + idle, 3))
        frames.append([list(p) for p in pos])
    return {"angles_deg": angles, "points": frames, "fps": fps}


def verlet_keyframes_jsx(layer_name, bake, fps=30):
    """ExtendScript that bakes one strand's verlet angles onto the
    layer's Rotation as one keyframe per frame (linear
    interpolation). It clears the live spring expression first --
    an expression would override the keyframes -- so run it only
    on a copy of the rigged comp, or re-run the rig builder to
    restore the live spring for posing."""
    angles = bake["angles_deg"]
    safe = str(layer_name).replace('"', '\\"')
    lines = [
        "// AMVCharSplit verlet bake -- layer \"%s\"" % safe,
        "// %d frames @ %s fps. Baked from the single-driver head"
        " angle series; the live analytic spring stays for posing,"
        " this bake is for final renders (PLAN_v08 Step 4)." % (
            len(angles), fps),
        "(function () {",
        "  var comp = app.project.activeItem;",
        "  if (!(comp && comp instanceof CompItem)) {",
        "    alert(\"AMVCharSplit bake: open the rigged comp first.\");",
        "    return;",
        "  }",
        "  var layer = comp.layer(\"%s\");" % safe,
        "  if (!layer) {",
        "    alert(\"AMVCharSplit bake: layer \\\"%s\\\" not found.\");"
        % safe,
        "    return;",
        "  }",
        "  var rot = layer.property(\"Rotation\");",
        "  rot.expression = \"\";",
    ]
    for i, deg in enumerate(angles):
        lines.append("  rot.setValueAtTime(%s, %s);"
                     % (round(i / float(fps), 4), deg))
    lines += [
        "  for (var k = 1; k <= rot.numKeys; k++) {",
        "    rot.setInterpolationTypeAtKey"
        "(k, KeyframeInterpolationType.LINEAR);",
        "  }",
        "})();",
    ]
    return "\n".join(lines)


def bake_rig(rig, head_angles, fps=30, **kw):
    """Bake every part with physics in a rig dict over one shared
    head-angle series. Returns {layer_name: verlet_bake(...)} for
    the hair parts only; parts without physics are skipped."""
    out = {}
    for part in rig.get("parts", []):
        phys = part.get("physics")
        if not phys:
            continue
        out[part["layer"]] = verlet_bake(head_angles, phys, fps=fps,
                                         **kw)
    return out


def bake_rig_jsx(rig, head_angles, fps=30, **kw):
    """One ExtendScript bake pass for the whole rig: a per-layer
    keyframe block for every part with physics."""
    bakes = bake_rig(rig, head_angles, fps=fps, **kw)
    blocks = [verlet_keyframes_jsx(name, bake, fps=fps)
              for name, bake in bakes.items()]
    return "\n\n".join(blocks)


# ---------------------------------------------------------------------
# Geometry: joints from the parts' own boxes.
# ---------------------------------------------------------------------

def _limb_joints(rec, centre_x, pole_frac, mask=None):
    """Shoulder/hip, elbow/knee, wrist/ankle for one limb layer.
    With the layer's alpha mask, joints are medians of the top /
    middle / bottom pixel bands -- robust to the stray fragments a
    real split leaves in a layer (a thin strip running up the side
    of the image must not drag the hip to the character's waist).
    Without a mask, fall back to bbox corners. The middle joint is
    pushed outward (the pole) so the IK bend direction is defined
    in the picture plane."""
    if mask is not None and int(mask.sum()) > 200:
        # row profile first: a fragment strip contributes a few
        # pixels per row, the limb's own mass contributes many --
        # rows below 35% of the typical full row belong to debris
        # and are excluded from the limb's vertical extent entirely
        counts = mask.sum(axis=1)
        nz = counts[counts > 0]
        thr = max(8.0, 0.35 * float(np.percentile(nz, 90)))
        good = np.nonzero(counts >= thr)[0]
        if len(good) < 20:
            good = np.nonzero(counts > 0)[0]
        y_lo, y_hi = float(good[0]), float(good[-1])
        span = max(1.0, y_hi - y_lo)

        def band(lo, hi):
            rows = good[(good >= y_lo + span * lo)
                        & (good <= y_lo + span * hi)]
            if len(rows) == 0:
                rows = good
            allx = np.concatenate([np.nonzero(mask[r])[0] for r in rows])
            return [float(np.median(allx)),
                    float(np.median(rows))]

        start = band(0.0, 0.08)
        end = band(0.92, 1.0)
        mid = band(0.44, 0.56)
        side = 1.0 if mid[0] >= centre_x else -1.0
        mid[0] += side * pole_frac * _dist(start, end)
        return [start, mid, end]
    x1, y1, x2, y2 = [float(v) for v in rec["bbox"]]
    top = [(x1, y1), (x2, y1)]
    start = min(top, key=lambda p: abs(p[0] - centre_x))
    start = [start[0], y1 + (y2 - y1) * 0.05]
    corners = [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]
    end = max(corners, key=lambda p: _dist(p, start))
    end = [end[0], end[1]]
    mid = [start[0] + (end[0] - start[0]) * 0.52,
           start[1] + (end[1] - start[1]) * 0.52]
    side = 1.0 if mid[0] >= centre_x else -1.0
    mid[0] += side * pole_frac * _dist(start, end)
    return [list(start), mid, end]


def _bend_sign(start, mid, end):
    """Pick the IK branch whose elbow/knee lands on the same side of
    the start->end line as the (pole-offset) rest middle joint.
    Verified against the closed-form solution at build time."""
    a = _dist(start, mid)
    b = _dist(mid, end)
    d = max(1e-6, _dist(start, end))
    phi = math.atan2(end[1] - start[1], end[0] - start[0])
    alpha = math.acos(max(-1.0, min(1.0,
                                    (a * a + d * d - b * b) / (2 * a * d))))
    for s in (1, -1):
        th = phi - s * alpha
        e = [start[0] + a * math.cos(th), start[1] + a * math.sin(th)]
        if _dist(e, mid) < 1.0:
            return s
    # fall back to whichever solution is closer to the rest joint
    best, best_d = 1, None
    for s in (1, -1):
        th = phi - s * alpha
        e = [start[0] + a * math.cos(th), start[1] + a * math.sin(th)]
        dd = _dist(e, mid)
        if best_d is None or dd < best_d:
            best, best_d = s, dd
    return best


# Canonical taxonomy bases that follow BONE_HEAD without hair
# physics: the face plate, its features (glasses/blush included --
# both floated unassigned until noticed, 2026-11-21 / cycle 5222)
# and headwear. Assignment resolves every layer name through
# taxonomy.parse_layer_name (cycle 5236): the old literal
# prefix/exact matching read a sided piece's side off the last
# character, so "arm-l piece 02" (stored x3) followed the RIGHT
# shoulder -- likewise leg/footwear/sleeve pieces and
# "arm-l_inpainted" -- while singular "ear-l" (stored x1), unsided
# "legs", capitalised "Face"/"Neck" and "face_inpainted" floated
# unassigned, and lookalikes ("topwearXYZ") were rigged as real
# parts. Canonical base+side fixes all of those at once.
_HEAD_BASES = ("face", "ear", "iris", "eyewhite", "eyelash",
               "eyebrow", "nose", "mouth", "blush", "glasses",
               "headwear")
_TORSO_BASES = ("topwear", "bodice", "collar", "bottomwear",
                "belt", "hands")


def sheet_view_labels(manifest):
    """View labels of a multi-view sheet manifest, else [].

    A sheet result holds several figures on one canvas with
    view-prefixed layer names ("front face", "side topwear");
    it has no single skeleton.  Each view's own split lives in
    views/<label>/ with an unprefixed manifest, and that is
    what gets rigged."""
    if not isinstance(manifest, dict):
        return []
    views = manifest.get("views")
    if not isinstance(views, list):
        return []
    return [v["label"] for v in views
            if isinstance(v, dict)
            and isinstance(v.get("label"), str) and v["label"]]


def build_rig(manifest, alpha_of=None):
    """manifest: a parsed AMVCharSplit manifest dict.
    alpha_of: optional callable layer-name -> bool mask (the layer's
    alpha), used to place limb joints on the part's real pixels
    instead of its (possibly fragment-inflated) bbox.
    Returns the rig specification dict (see module docstring).

    Raises ValueError for a multi-view sheet manifest (loop
    cycle 5174): rigging the sheet root used to succeed
    silently -- measured on the stored sheet, 39 of 43 layers
    unassigned (view-prefixed names match no part rule), no
    limb chains or pins, head/torso joints guessed across all
    three figures, and only the back view's hair got physics
    because its names happen to start with "back hair".
    AMVCharSplit_Rig.jsx imports rig.json blindly, so AE built
    that guessed skeleton while the CLI reported success."""
    labels = sheet_view_labels(manifest) \
        if isinstance(manifest, dict) else []
    if labels:
        raise ValueError(
            "this is a multi-view sheet result (views: "
            + ", ".join(labels) + "); a sheet has no single "
            "rig -- rig each view's own folder instead: "
            + ", ".join(f"views/{label}" for label in labels))
    # Loop cycle 5183: a wrong-shape manifest (list manifest,
    # string layers, layer with no file/bbox, string canvas)
    # threw raw AttributeError/TypeError/KeyError here and in
    # write_rig's file map -- the CLI catches only
    # OSError/ValueError, so the panel showed a traceback
    # instead of the ae-check diagnostic cycles 5180-5182
    # point at.  Refuse cleanly before building anything.
    from .aeplan import manifest_shape_problem
    problem = manifest_shape_problem(manifest, require_bbox=True)
    if problem:
        raise ValueError(
            f"manifest.json is not a usable split manifest "
            f"({problem}); no rig written -- run ae-check on "
            "the result folder, or re-split")
    canvas = manifest.get("canvas") or {}
    W = float(canvas.get("width", 1000))
    H = float(canvas.get("height", 1000))
    # Core geometry anchors resolve through the taxonomy, like
    # part assignment (cycle 5236): exact-name lookup read a
    # manifest whose only face/topwear/limbs were variant
    # spellings ("Face", "Topwear", "Arm-l", "Leg-l", a
    # sleeve-only "Sleeve-r") as no face and no topwear, guessed
    # the head/torso joints, built no limb chains and emitted
    # no pins, while assignment rigged those same layers to
    # HEAD/TORSO.  Exact spelling wins; a unique variant
    # resolves; several variant spellings of one section are
    # ambiguous and never guessed (named in warnings); pieces,
    # _inpainted twins, view-prefixed and lookalike names are
    # different sections and never anchor geometry.  A duplicate
    # exact name keeps the first plate, mirroring the other
    # consumers (the old dict kept the last).
    # Unknown/combined sections (loop cycle 5279, gate 10 mirror):
    # a joined piece under a known name ("front hair" recorded
    # combined_from front+back hair, a combined "face"/"arm-l")
    # rigged silently -- bone, hair physics, puppet pins, and the
    # head/torso/limb geometry anchored on the joined bbox --
    # while an unknown combined layer ("front hair combined",
    # bare "hair") sat in unassigned with no reason named.  A
    # joined piece is not its own section, so it is never rigged
    # as one: named in warnings, left unassigned, and excluded
    # from the anchor map so a clean variant/duplicate spelling
    # of the section can still anchor.  A single-constituent
    # rename stays clean and rigs normally.
    warnings = []
    section_problem = {}
    for r in manifest["layers"]:
        why = _section_problem(r)
        if why:
            section_problem[id(r)] = why
            note = (f"{r['name']!r}: {why}; not rigged (no bone, "
                    "physics or pins, not a geometry anchor) -- "
                    "split it back into its own sections")
            if note not in warnings:
                warnings.append(note)
    first_by_name = {}
    for r in manifest["layers"]:
        if id(r) not in section_problem:
            first_by_name.setdefault(r["name"], r)
    _rec_cache = {}

    def rec(name):
        if name not in _rec_cache:
            found, ambiguous = resolve_reference(
                name, first_by_name)
            if ambiguous:
                warnings.append(
                    f"several variant spellings of {name!r} and "
                    f"no exact {name!r} layer; ambiguous, not "
                    "used as a geometry anchor")
            _rec_cache[name] = found
        return _rec_cache[name]

    # ---- core joints -------------------------------------------------
    face = rec("face")
    face_box = manifest.get("face_box")
    if face_box:
        fx1, fy1, fx2, fy2 = [float(v) for v in face_box]
    elif face:
        fx1, fy1, fx2, fy2 = [float(v) for v in face["bbox"]]
    else:
        fx1, fy1, fx2, fy2 = W * 0.35, H * 0.05, W * 0.65, H * 0.3
        warnings.append("no face found; head joints are guessed")
    head = [(fx1 + fx2) / 2.0, (fy1 + fy2) / 2.0]
    fh = max(20.0, fy2 - fy1)
    neck = [head[0], fy2 - fh * 0.08]

    tw = rec("topwear")
    if tw:
        tx1, ty1, tx2, ty2 = [float(v) for v in tw["bbox"]]
        torso = [(tx1 + tx2) / 2.0, ty1 + (ty2 - ty1) * 0.20]
        root = [(tx1 + tx2) / 2.0, ty1 + (ty2 - ty1) * 0.55]
    else:
        torso = [head[0], fy2 + fh * 0.7]
        root = [head[0], fy2 + fh * 1.5]
        warnings.append("no topwear; torso/root joints are guessed")
    leg_recs = [rec("leg-l"), rec("leg-r")]
    if any(leg_recs):
        tops = [r["bbox"][1] for r in leg_recs if r]
        root[1] = min(root[1], min(tops) - fh * 0.05)
        root[0] = sum(_bbox_c(r["bbox"])[0] for r in leg_recs if r) \
            / max(1, sum(1 for r in leg_recs if r))

    bones = []          # name, parent, world pos
    bone_pos = {}

    def bone(name, parent, pos):
        bones.append({"name": name, "parent": parent,
                      "pos": [round(pos[0], 1), round(pos[1], 1)]})
        bone_pos[name] = [float(pos[0]), float(pos[1])]

    bone("BONE_ROOT", None, root)
    bone("BONE_TORSO", "BONE_ROOT", torso)
    bone("BONE_NECK", "BONE_TORSO", neck)
    bone("BONE_HEAD", "BONE_NECK", head)

    # ---- limb chains ---------------------------------------------------
    chains = []
    controllers = [{"name": "CTRL_MASTER", "parent": None,
                    "pos": [0.0, 0.0]}]

    def chain(kind, side, limb_rec, sleeve_rec=None):
        src = limb_rec or sleeve_rec
        if src is None:
            return None
        centre_x = root[0]
        mask = None
        if alpha_of is not None and limb_rec is not None:
            try:
                mask = alpha_of(limb_rec["name"])
            except Exception:
                mask = None
        start, mid, end = _limb_joints(src, centre_x,
                                       0.05 if kind == "arm" else 0.035,
                                       mask=mask)
        up = "SHOULDER" if kind == "arm" else "HIP"
        lo = "ELBOW" if kind == "arm" else "KNEE"
        en = "WRIST" if kind == "arm" else "ANKLE"
        S = side.upper()
        b_up, b_lo, b_en = f"BONE_{up}_{S}", f"BONE_{lo}_{S}", \
            f"BONE_{en}_{S}"
        bone(b_up, "BONE_TORSO" if kind == "arm" else "BONE_ROOT",
             start)
        bone(b_lo, b_up, mid)
        bone(b_en, b_lo, end)
        ctrl = f"CTRL_{'HAND' if kind == 'arm' else 'FOOT'}_{S}"
        controllers.append({"name": ctrl, "parent": "CTRL_MASTER",
                            "pos": [round(end[0], 1), round(end[1], 1)]})
        ch = {"kind": kind, "side": side, "name": f"{kind}-{side}",
              "bones": [b_up, b_lo, b_en],
              "lengths": [round(_dist(start, mid), 2),
                          round(_dist(mid, end), 2)],
              "ctrl": ctrl,
              "bend": _bend_sign(start, mid, end)}
        ch["upper_expr"] = _ik_upper_expr(ch)
        ch["lower_expr"] = _ik_lower_expr(ch)
        chains.append(ch)
        return ch

    arm_l = chain("arm", "l", rec("arm-l"), rec("sleeve-l"))
    arm_r = chain("arm", "r", rec("arm-r"), rec("sleeve-r"))
    leg_l = chain("leg", "l", rec("leg-l"))
    leg_r = chain("leg", "r", rec("leg-r"))

    # local positions (rest pose is all translations)
    for b in bones:
        if b["parent"] and b["parent"] in bone_pos:
            b["local"] = [round(b["pos"][0] - bone_pos[b["parent"]][0], 1),
                          round(b["pos"][1] - bone_pos[b["parent"]][1], 1)]
        else:
            b["local"] = list(b["pos"])
    expr_by_bone = {}
    for ch in chains:
        expr_by_bone[ch["bones"][0]] = ch["upper_expr"]
        expr_by_bone[ch["bones"][1]] = ch["lower_expr"]
    for b in bones:
        if b["name"] in expr_by_bone:
            b["rotation_expr"] = expr_by_bone[b["name"]]

    # ---- hair physics --------------------------------------------------
    def phys_for(rec_, kind, idx):
        length = max(30.0, rec_["bbox"][3] - rec_["bbox"][1])
        frac = min(1.0, length / max(1.0, H))
        if kind == "strand":
            k = 92.0 - 52.0 * frac
            zeta, gain, lean = 0.20, 0.22, 0.35
            idle_a = 0.9
            # phase lag cascades 0/1/2 frames by strand order, so
            # neighbouring strands fling one frame apart (AFP Hair
            # Rig's per-strand Delay, PLAN_v08 Step 4)
            delay, group = idx % 3, "Strands"
        elif kind == "back":
            k = (88.0 - 50.0 * frac) * 0.55
            zeta, gain, lean = 0.28, 0.34, 0.5
            idle_a = 0.6
            delay, group = 1, "Back"
        else:  # front hair / hair base
            k = 88.0 - 48.0 * frac
            zeta, gain, lean = 0.30, 0.20, 0.4
            idle_a = 0.5
            delay, group = 0, "Front"
        c = 2.0 * math.sqrt(k) * zeta
        return {"stiffness": round(k, 2), "damping": round(c, 2),
                "gain": gain, "lean": lean,
                "length": round(length, 1),
                "idle_freq": round(2.6 + 0.35 * (idx % 5), 2),
                "idle_amp": idle_a,
                "phase": round(idx * 1.37, 2),
                "delay_frames": delay, "group": group}

    # ---- part assignment -------------------------------------------------
    parts = []
    unassigned = []
    strand_idx = 0
    for r in sorted(manifest["layers"], key=lambda x: x["z"]):
        name = r["name"]
        entry = {"layer": name, "file": r["file"], "z": r["z"],
                 "pivot": [round(float(r["pivot"][0]), 1),
                           round(float(r["pivot"][1]), 1)],
                 "bone": None, "physics": None, "rotation_expr": None}
        parsed = parse_layer_name(name)
        base, side = parsed["base"], parsed["side"]
        arm_ch = arm_l if side == "l" else arm_r if side == "r" \
            else None
        leg_ch = leg_l if side == "l" else leg_r if side == "r" \
            else None
        if id(r) in section_problem:
            # named in warnings above; a joined/unknown piece
            # gets no bone or physics and does not consume a
            # strand physics slot
            unassigned.append(name)
        elif base == "hair strand":
            entry["bone"] = "BONE_HEAD"
            entry["physics"] = phys_for(r, "strand", strand_idx)
            strand_idx += 1
        elif base == "back hair":
            entry["bone"] = "BONE_HEAD"
            entry["physics"] = phys_for(r, "back", 2)
        elif base in ("front hair", "hair base"):
            entry["bone"] = "BONE_HEAD"
            entry["physics"] = phys_for(r, "front", 1)
        elif base in _HEAD_BASES:
            entry["bone"] = "BONE_HEAD"
        elif base == "neck":
            entry["bone"] = "BONE_NECK"
        elif base in ("arm", "sleeve"):
            entry["bone"] = arm_ch["bones"][0] if arm_ch \
                else "BONE_TORSO"
        elif base == "handwear":
            entry["bone"] = arm_ch["bones"][2] if arm_ch \
                else "BONE_TORSO"
        elif base == "hands" and side in ("l", "r"):
            # separated hands-l/r (B2 verdict 10) ride their
            # wrist bone; unsided clasped `hands` stays on
            # the torso below -- one wrist would drag the pair
            entry["bone"] = arm_ch["bones"][2] if arm_ch \
                else "BONE_TORSO"
        elif base == "leg":
            # Unsided "legs" is the pair in one layer: it follows
            # BONE_ROOT, not one hip (cf. clasped "hands" on torso).
            entry["bone"] = leg_ch["bones"][0] if leg_ch \
                else "BONE_ROOT"
        elif base == "hosiery":
            # Sock/tights ride the lower leg (cycle 5363).
            entry["bone"] = leg_ch["bones"][1] if leg_ch \
                else "BONE_ROOT"
        elif base == "footwear":
            entry["bone"] = leg_ch["bones"][2] if leg_ch \
                else "BONE_ROOT"
        elif base in _TORSO_BASES:
            # Includes belt (waist garment carved out of topwear)
            # and clasped hands (one un-sided layer on the chest;
            # one wrist would drag the whole pair).
            entry["bone"] = "BONE_TORSO"
        elif base == "weapon":
            # weapon-l/r ride the wrist (hand) bone of their
            # side, own null in AE; unsided weapon is head/
            # centre mounted (Denji head chainsaw) -> BONE_HEAD
            if side in ("l", "r") and arm_ch:
                entry["bone"] = arm_ch["bones"][2]
            elif side in ("l", "r"):
                entry["bone"] = "BONE_TORSO"
            else:
                entry["bone"] = "BONE_HEAD"
        elif base in ("background", "prop"):
            entry["bone"] = None
        else:
            unassigned.append(name)
        if entry["physics"]:
            entry["rotation_expr"] = _spring_expr(entry["physics"])
        if entry["bone"] and entry["bone"] in bone_pos:
            bp = bone_pos[entry["bone"]]
            entry["local"] = [round(entry["pivot"][0] - bp[0], 1),
                              round(entry["pivot"][1] - bp[1], 1)]
        else:
            entry["local"] = list(entry["pivot"])
        parts.append(entry)

    # ---- puppet pins -------------------------------------------------
    pins = []

    def limb_pins(layer_name, ch):
        if not ch or not layer_name:
            return
        joints = []
        for bn in ch["bones"]:
            joints.append(bone_pos[bn])
        names = (["PIN_shoulder", "PIN_elbow", "PIN_wrist"]
                 if ch["kind"] == "arm"
                 else ["PIN_hip", "PIN_knee", "PIN_ankle"])
        pins.append({"layer": layer_name, "pins": [
            {"name": nm, "pos": [round(p[0], 1), round(p[1], 1)],
             "expr": _pin_joint_expr(bn)}
            for nm, p, bn in zip(names, joints, ch["bones"])]})

    # An arm chain can be built from the sleeve alone (no arm
    # layer emitted -- stored sheet front view: sleeve-r present,
    # arm-r absent). Pinning "arm-r" then names a layer that is
    # not in the manifest or the comp: PIN_MAP sends the user to
    # place pins on a nonexistent layer, wirePins can never find
    # them, and ae-check flags the freshly generated rig as stale
    # (loop cycle 5178). Pin the layer that exists -- the sleeve
    # bends with the arm chain either way -- under its emitted
    # spelling, so a variant-spelled anchor ("Arm-l", "Sleeve-r",
    # "Leg-l") is pinned by the name AE actually holds.
    for side, ch in (("l", arm_l), ("r", arm_r)):
        anchor = rec(f"arm-{side}") or rec(f"sleeve-{side}")
        limb_pins(anchor["name"] if anchor else None, ch)
    for side, ch in (("l", leg_l), ("r", leg_r)):
        anchor = rec(f"leg-{side}")
        limb_pins(anchor["name"] if anchor else None, ch)

    # garment hem: weighted blend of ROOT and the two hip bones, so a
    # skirt/dress hem is dragged by the legs in proportion (weights)
    if tw and (leg_l or leg_r):
        tx1, ty1, tx2, ty2 = [float(v) for v in tw["bbox"]]
        hem = []
        for frac, near in ((0.16, leg_l), (0.84, leg_r)):
            p = [tx1 + (tx2 - tx1) * frac, ty2 - (ty2 - ty1) * 0.04]
            infl = [("BONE_ROOT", 0.55)]
            if near:
                infl.append((near["bones"][0], 0.45))
            off = list(p)
            for bn, w in infl:
                off[0] -= bone_pos[bn][0] * w
                off[1] -= bone_pos[bn][1] * w
            hem.append({"name": "PIN_hem_l" if frac < 0.5 else "PIN_hem_r",
                        "pos": [round(p[0], 1), round(p[1], 1)],
                        "expr": _pin_blend_expr(
                            infl, [round(off[0], 1), round(off[1], 1)])})
        pins.append({"layer": tw["name"], "pins": hem})

    base = os.path.basename(str(manifest.get("source") or "character"))
    rig = {
        "rig_version": RIG_VERSION,
        "comp": {"name": os.path.splitext(base)[0] + "_RIGGED",
                 "width": int(W), "height": int(H),
                 "fps": 30, "duration": 20},
        "controls": [
            {"match": "ADBE Checkbox Control", "name": "Hair Physics",
             "value": 1},
            {"match": "ADBE Slider Control", "name": "Hair Sway",
             "value": 100},
            {"match": "ADBE Slider Control", "name": "Hair Stiffness",
             "value": 100},
            {"match": "ADBE Slider Control", "name": "Idle Sway",
             "value": 50},
            # Step 4 single-driver pattern (PLAN_v08, AFP Hair Rig):
            # one shared wind control (0..100, 50 = calm) and one
            # gain slider per hair group, all on CTRL_MASTER.
            {"match": "ADBE Slider Control", "name": "Hair Wind",
             "value": 50},
            # E's Char Rig wind vector: direction (0deg = blowing
            # right, 180 = left) x strength, gust modulates it.
            {"match": "ADBE Angle Control", "name": "Wind Direction",
             "value": 0},
            {"match": "ADBE Slider Control", "name": "Wind Strength",
             "value": 0},
            {"match": "ADBE Slider Control", "name": "Wind Gust",
             "value": 25},
            # Seeded turbulence flutter on the wind vector; seed
            # replays identically live and in the verlet bake.
            {"match": "ADBE Slider Control",
             "name": "Wind Turbulence", "value": 0},
            {"match": "ADBE Slider Control", "name": "Wind Seed",
             "value": 1},
            # Master trims above the per-group gains: amplitude,
            # idle/gust/turbulence frequency, extra phase-lag
            # frames for every strand (manual override).
            {"match": "ADBE Slider Control", "name": "Master Amp",
             "value": 100},
            {"match": "ADBE Slider Control", "name": "Master Freq",
             "value": 100},
            {"match": "ADBE Slider Control", "name": "Master Delay",
             "value": 0},
            {"match": "ADBE Slider Control", "name": "Hair Gain Front",
             "value": 100},
            {"match": "ADBE Slider Control", "name": "Hair Gain Back",
             "value": 100},
            {"match": "ADBE Slider Control", "name": "Hair Gain Strands",
             "value": 100},
            {"match": "ADBE Checkbox Control", "name": "IK Arms",
             "value": 1},
            {"match": "ADBE Checkbox Control", "name": "IK Legs",
             "value": 1},
        ],
        # Wind presets ship as data so the panel/AE side can offer
        # Still/Soft/Normal/Windy/Storm without hard-coding values;
        # apply_wind_preset is the reference application.
        "wind_presets": WIND_PRESETS,
        "bones": bones,
        "controllers": controllers,
        "chains": chains,
        "parts": parts,
        "pins": pins,
        "unassigned": unassigned,
        "warnings": warnings,
    }
    return rig


def write_rig(result_dir):
    """Read <result_dir>/manifest.json, write rig.json + PIN_MAP.txt
    into the same folder. Returns the rig dict.

    A sheet result is refused before anything is written (see
    build_rig), naming the per-view folders that do hold a
    riggable manifest; an existing root rig.json/PIN_MAP.txt
    is left untouched, never silently refreshed into the
    guessed cross-figure skeleton."""
    with open(os.path.join(result_dir, "manifest.json")) as f:
        manifest = json.load(f)
    labels = sheet_view_labels(manifest)
    if labels:
        ready = [label for label in labels
                 if os.path.exists(os.path.join(
                     result_dir, "views", label, "manifest.json"))]
        hint = ("rig each view's own folder instead: "
                + ", ".join(f"views/{label}" for label in ready)
                if ready else
                "no views/<label>/manifest.json was found to "
                "rig either -- re-split the sheet first")
        if os.path.exists(os.path.join(result_dir, "rig.json")):
            hint += ("; the existing root rig.json was left "
                     "untouched and does not describe this sheet")
        raise ValueError(
            "this is a multi-view sheet result (views: "
            + ", ".join(labels) + "); a sheet has no single "
            "rig -- " + hint)
    # Wrong-shape refusal before the file map dereferences
    # layers (loop cycle 5183; build_rig re-checks).
    from .aeplan import manifest_shape_problem
    problem = manifest_shape_problem(manifest, require_bbox=True)
    if problem:
        raise ValueError(
            f"manifest.json is not a usable split manifest "
            f"({problem}); no rig written -- run ae-check on "
            "the result folder, or re-split")
    # Loop cycle 5187: the layer plates themselves must be
    # usable (mirrors combine/restore cycle 5186).  write_rig
    # loaded limb plates for alpha masks with failures
    # swallowed into the bbox fallback, so a corrupt, missing,
    # wrong-size or alpha-less plate still produced rig.json +
    # PIN_MAP.txt and a success exit -- naming layers AE
    # cannot import (Rig.jsx then builds a partial comp), and
    # a wrong-size opaque limb plate silently placed joints in
    # thumbnail coordinates.  Refuse before writing anything;
    # an existing rig.json is left untouched.
    missing = [r["name"] for r in manifest["layers"]
               if not os.path.isfile(
                   os.path.join(result_dir, r["file"]))]
    if missing:
        raise ValueError(
            f"layer file(s) missing for {missing}; no rig "
            "written -- run ae-check on the result folder, "
            "or re-split")
    from .aeplan import layer_file_problems
    file_problems = layer_file_problems(
        result_dir, manifest,
        (manifest["canvas"]["width"],
         manifest["canvas"]["height"]))
    if file_problems:
        raise ValueError(
            "layer file(s) are not usable plates -- "
            + "; ".join(file_problems)
            + "; no rig written -- run ae-check on the "
            "result folder, or re-split")
    # First plate wins for a duplicate name, matching build_rig's
    # anchor resolution -- alpha from a later duplicate would
    # place joints on a different plate than the anchor record.
    # A joined/unknown record is never the anchor (cycle 5279),
    # so its plate is not the alpha source either.
    files = {}
    for r in manifest["layers"]:
        if not _section_problem(r):
            files.setdefault(r["name"], r["file"])
    cache = {}

    def alpha_of(name):
        if name not in cache:
            from PIL import Image
            im = Image.open(os.path.join(result_dir, files[name]))
            cache[name] = np.asarray(im)[:, :, 3] > 12
        return cache[name]

    rig = build_rig(manifest, alpha_of=alpha_of)
    with open(os.path.join(result_dir, "rig.json"), "w") as f:
        json.dump(rig, f, indent=2)
    lines = ["AMVCharSplit puppet-pin map",
             "Adobe does not let scripts create puppet pins (they come",
             "out disabled), so place these pins BY HAND in the rigged",
             "comp: select the layer, take the Puppet Pin tool, click",
             "at each position (layer-space pixels = comp pixels at",
             "rest), rename the pin to the given name (select it in",
             "the timeline and press Enter), then run",
             "AMVCharSplit_Rig.jsx again and choose Attach.",
             ""]
    for spec in rig["pins"]:
        lines.append(f"Layer: {spec['layer']}")
        for p in spec["pins"]:
            lines.append(f"  {p['name']:14s} at ({p['pos'][0]}, {p['pos'][1]})")
    with open(os.path.join(result_dir, "PIN_MAP.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return rig
