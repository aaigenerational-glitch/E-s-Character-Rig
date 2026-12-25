"""After Effects ExtendScript (.jsx) export for E's Char Rig.

``generate_ae_jsx(project)`` turns a plain-dict project description
into a self-contained ExtendScript that, when run inside After
Effects (File > Scripts > Run Script File), builds:

- a project folder and a comp sized to the canvas,
- one footage layer per character part, imported from PNG files
  under an editable ``BASE_FOLDER`` variable at the top of the
  script, stacked back-to-front, anchor/position at each part's
  pivot, with opacity, visibility and parenting by name,
- the rig nulls, including ``CTRL_MASTER`` carrying the shared
  Slider / Angle / Checkbox controls (Hair Physics, Wind
  Direction/Strength/Gust/Turbulence/Seed, Master Amp/Freq/Delay,
  Hair Sway/Stiffness, Idle Sway, IK Stiffness),
- two-bone IK: an ``IK_<chain>_TARGET`` null per chain plus
  position/rotation expressions on the mid and end nulls solving
  the elbow from the law of cosines, with the bend sign from
  ``bend_direction``, joint limits, and stiffness blended against
  ``CTRL_MASTER``'s IK Stiffness slider,
- hair physics: layers flagged ``hair`` get a rotation expression
  (analytic spring/sway driven by parent rotation velocity, wind,
  gust, turbulence and idle sway, all trimmed by CTRL_MASTER),
- guided puppet pins: a ``PIN_<name>`` guide null at every manual
  pin position.

Honest limitation -- puppet pins: ExtendScript cannot create
puppet pins.  Adobe never exposed pin creation to scripting; a
puppet mesh only exists after a human clicks with the Puppet Pin
tool.  So pins are exported as guide nulls with instructions (in
the script header, on each guide's layer comment, and on a
``README_PINS`` guide text layer): click each guide with the
Puppet Pin tool, name the pins to match the guides, then let the
panel / rig wiring drive them.  Nothing here pretends otherwise.

Project dict shape (all positions are comp coordinates)::

    {"name": "character",                    # comp/folder name
     "canvas": {"width": 1600, "height": 1600},   # or (w, h),
     "fps": 30, "duration": 20,              # or width/height keys
     "base_folder": "path/to/export",        # editable in the JSX
     "layers": [                             # bottom-to-top
        {"name": "back hair", "file": "layers/001_back_hair.png",
         "offset": [x, y],        # layer top-left on canvas
         "pivot": [x, y],         # anchor point, comp coords
         "parent": "BONE_HEAD",   # layer or null name, optional
         "opacity": 0..255, "visible": True, "hair": True}],
     "nulls": [{"name": "BONE_HEAD", "pos": [x, y],
                "parent": "BONE_NECK"}],
     "pins": [{"name": "shoulder", "layer": "arm-l",
               "pos": [x, y], "parent_null": "BONE_SHOULDER_L"}],
     "ik_chains": [{"name": "arm-l", "root": "IK_ARM_L_ROOT",
                    "mid": "IK_ARM_L_MID", "end": "IK_ARM_L_END",
                    "bend_direction": -1,   # or +1
                    "stiffness": 0..1,      # 0 = full IK solve
                    "limits": {"min": 20, "max": 170},  # degrees,
                    # interior angle at the mid joint; or [min, max]
                    "root_pos": [x, y], "mid_pos": [x, y],
                    "end_pos": [x, y]}],   # optional if root/mid/end
                    # already name nulls or layers with positions
     "controls": {"Wind Strength": 40}}     # optional CTRL overrides

``write_ae_export`` writes the PNGs, ``rig.json`` and
``SendToAE.jsx`` into a folder in one call.
"""
import copy
import json
import math
import os
import re
import shutil

import numpy as np
from PIL import Image

__all__ = ["generate_ae_jsx", "write_ae_export", "CTRL_CONTROLS"]

# CTRL_MASTER controls: (name, AE match name, default value).
# Defaults mirror rig.py so a JSX-built rig behaves like a
# panel-built one before the animator touches anything.
CTRL_CONTROLS = [
    ("Hair Physics", "ADBE Checkbox Control", 1),
    ("Wind Direction", "ADBE Angle Control", 0),
    ("Wind Strength", "ADBE Slider Control", 0),
    ("Wind Gust", "ADBE Slider Control", 25),
    ("Wind Turbulence", "ADBE Slider Control", 0),
    ("Wind Seed", "ADBE Slider Control", 1),
    ("Master Amp", "ADBE Slider Control", 100),
    ("Master Freq", "ADBE Slider Control", 100),
    ("Master Delay", "ADBE Slider Control", 0),
    ("Hair Sway", "ADBE Slider Control", 100),
    ("Hair Stiffness", "ADBE Slider Control", 100),
    ("Idle Sway", "ADBE Slider Control", 50),
    ("IK Stiffness", "ADBE Slider Control", 100),
]

_PIN_HONESTY = (
    "ExtendScript cannot create puppet pins: Adobe never exposed "
    "pin creation to scripting, and a puppet mesh only exists "
    "after a human clicks with the Puppet Pin tool.  Each "
    "PIN_<name> guide null below marks where to click.  Select "
    "the named layer, click every guide with the Puppet Pin "
    "tool, rename the pins to match the guides, then run the "
    "E's Char Rig panel / rig wiring to drive them.")


# --------------------------------------------------------------------
# normalisation helpers
# --------------------------------------------------------------------

def _js(value):
    """A safe ExtendScript string literal for ``value``."""
    return json.dumps(str(value), ensure_ascii=True)


def _comment(text):
    """Text safe to embed in a // comment (no line breaks)."""
    return re.sub(r"[\r\n]+", " ", str(text)).replace("*/", "* /")


def _num(value, what):
    if isinstance(value, bool) or not isinstance(
            value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{what} must be a finite number, "
                         f"got {value!r}")
    return float(value)


def _fmt(value):
    """Compact JS number literal."""
    value = float(value)
    if value == int(value) and abs(value) < 1e15:
        return str(int(value))
    return repr(round(value, 4))


def _pos(value, what, default=None):
    if value is None:
        return default
    try:
        x, y = value
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be an [x, y] pair, "
                         f"got {value!r}") from None
    return (_num(x, f"{what} x"), _num(y, f"{what} y"))


def _canvas(project):
    canvas = project.get("canvas")
    if isinstance(canvas, dict):
        width, height = canvas.get("width"), canvas.get("height")
    elif canvas is not None:
        try:
            width, height = canvas
        except (TypeError, ValueError):
            raise ValueError(
                "project canvas must be (width, height) or a dict "
                f"with width/height, got {canvas!r}") from None
    else:
        width, height = project.get("width"), project.get("height")
    if width is None or height is None:
        raise ValueError(
            "project needs a canvas size: 'canvas': (w, h) / "
            "{'width': w, 'height': h}, or width/height keys")
    width, height = int(width), int(height)
    if width <= 0 or height <= 0:
        raise ValueError(f"canvas size must be positive, got "
                         f"{width}x{height}")
    return width, height


def _safe_filename(name, fallback="layer"):
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("._")
    return safe or fallback


def _normalise(project):
    """Validate the project dict and resolve every name/position
    the JSX needs, so generation below is pure string building."""
    if not isinstance(project, dict):
        raise ValueError(f"project must be a dict, got "
                         f"{type(project).__name__}")
    width, height = _canvas(project)
    name = str(project.get("name") or "E's Char Rig")
    fps = _num(project.get("fps", 30), "fps")
    duration = _num(project.get("duration", 20), "duration")
    if fps <= 0 or duration <= 0:
        raise ValueError("fps and duration must be positive")

    layers, seen = [], {}
    for i, raw in enumerate(project.get("layers") or []):
        if not isinstance(raw, dict) or not raw.get("name"):
            raise ValueError(f"layer {i}: needs a 'name'")
        lname = str(raw["name"])
        if lname in seen:
            raise ValueError(f"duplicate layer/null name {lname!r}: "
                             "AE parenting by name would be "
                             "ambiguous")
        seen[lname] = "layer"
        offset = _pos(raw.get("offset"), f"layer {lname!r} offset",
                      (0.0, 0.0))
        pivot = _pos(raw.get("pivot"), f"layer {lname!r} pivot")
        if pivot is None:
            size = _pos(raw.get("size"), f"layer {lname!r} size")
            pivot = (offset[0] + size[0] / 2, offset[1] + size[1] / 2) \
                if size else offset
        opacity = raw.get("opacity", 255)
        if isinstance(opacity, bool) or not isinstance(
                opacity, (int, float)) or not 0 <= opacity <= 255:
            raise ValueError(
                f"layer {lname!r}: opacity must be 0..255, got "
                f"{opacity!r}")
        layers.append({
            "name": lname,
            "file": str(raw.get("file")
                        or f"layers/{_safe_filename(lname)}.png"),
            "offset": offset, "pivot": pivot,
            "parent": raw.get("parent"),
            "opacity": float(opacity) / 255.0 * 100.0,
            "visible": bool(raw.get("visible", True)),
            "hair": bool(raw.get("hair", False)),
        })

    nulls = []
    for i, raw in enumerate(project.get("nulls") or []):
        if not isinstance(raw, dict) or not raw.get("name"):
            raise ValueError(f"null {i}: needs a 'name'")
        nname = str(raw["name"])
        if nname in seen:
            raise ValueError(f"duplicate layer/null name {nname!r}")
        seen[nname] = "null"
        nulls.append({
            "name": nname,
            "pos": _pos(raw.get("pos"), f"null {nname!r} pos",
                        (width / 2, height / 2)),
            "parent": raw.get("parent"),
        })
    if "CTRL_MASTER" not in seen:
        nulls.insert(0, {"name": "CTRL_MASTER",
                         "pos": (80.0, 80.0), "parent": None})
        seen["CTRL_MASTER"] = "null"

    # Rest positions by name, for IK lengths / defaults.
    rest = {layer["name"]: layer["pivot"] for layer in layers}
    rest.update({null["name"]: null["pos"] for null in nulls})

    chains = []
    for i, raw in enumerate(project.get("ik_chains") or []):
        if not isinstance(raw, dict):
            raise ValueError(f"ik_chain {i}: expected dict")
        cname = str(raw.get("name") or f"chain-{i + 1}")
        joints = {}
        for role in ("root", "mid", "end"):
            jname = raw.get(role)
            if not jname:
                raise ValueError(
                    f"ik_chain {cname!r}: missing {role!r} name")
            jname = str(jname)
            pos = _pos(raw.get(f"{role}_pos"),
                       f"ik_chain {cname!r} {role}_pos")
            if pos is None:
                pos = rest.get(jname)
            if pos is None:
                # No geometry supplied: stagger placeholder joints
                # around canvas centre so the rig still builds and
                # the animator drags them into place.
                base = (width / 2, height * 0.4 + 60 * i)
                step = {"root": 0, "mid": 1, "end": 2}[role]
                pos = (base[0] + 90 * step, base[1] + 90 * step)
            if jname not in seen:
                nulls.append({"name": jname, "pos": pos,
                              "parent": None})
                seen[jname] = "null"
                rest[jname] = pos
            joints[role] = (jname, rest.get(jname, pos))
        bend_raw = raw.get("bend_direction", 1)
        if isinstance(bend_raw, (int, float)) \
                and not isinstance(bend_raw, bool):
            bend = -1 if bend_raw < 0 else 1
        else:
            bend = -1 if str(bend_raw).strip().lower() in (
                "-1", "-", "negative", "left", "backward",
                "back", "ccw") else 1
        stiffness = _num(raw.get("stiffness", 0),
                         f"ik_chain {cname!r} stiffness")
        if stiffness > 1:              # accept 0..100 too
            stiffness /= 100.0
        stiffness = min(1.0, max(0.0, stiffness))
        limits = raw.get("limits") or {}
        if isinstance(limits, (list, tuple)):
            lo, hi = limits
        else:
            lo, hi = limits.get("min", 0), limits.get("max", 180)
        lo = min(180.0, max(0.0, _num(lo, "limits min")))
        hi = min(180.0, max(lo, _num(hi, "limits max")))
        (root, root_pos), (mid, mid_pos), (end, end_pos) = (
            joints["root"], joints["mid"], joints["end"])
        len_a = max(1.0, math.dist(root_pos, mid_pos))
        len_b = max(1.0, math.dist(mid_pos, end_pos))
        # Interior-angle limits -> allowed root..target distance.
        def _dist_for(angle_deg):
            theta = math.radians(angle_deg)
            return math.sqrt(max(
                0.0, len_a ** 2 + len_b ** 2
                - 2 * len_a * len_b * math.cos(theta)))
        target = str(raw.get("target") or "IK_" + re.sub(
            r"[^A-Za-z0-9]+", "_", cname).strip("_").upper()
            + "_TARGET")
        if target in seen and target not in (root, mid, end):
            raise ValueError(f"duplicate layer/null name {target!r}")
        if target not in seen:
            nulls.append({"name": target, "pos": end_pos,
                          "parent": None})
            seen[target] = "null"
        chains.append({
            "name": cname, "root": root, "mid": mid, "end": end,
            "target": target, "bend": bend,
            "stiffness": stiffness, "len_a": len_a, "len_b": len_b,
            "root_pos": root_pos, "mid_pos": mid_pos,
            "d_min": max(abs(len_a - len_b) + 0.01,
                         _dist_for(lo)),
            "d_max": min(len_a + len_b - 0.01, _dist_for(hi)),
        })

    pins = []
    for i, raw in enumerate(project.get("pins") or []):
        if not isinstance(raw, dict) or not raw.get("name"):
            raise ValueError(f"pin {i}: needs a 'name'")
        pname = str(raw["name"])
        guide = pname if pname.startswith("PIN_") else f"PIN_{pname}"
        if guide in seen:
            raise ValueError(f"duplicate layer/null name {guide!r}")
        seen[guide] = "pin guide"
        pos = _pos(raw.get("pos"), f"pin {pname!r} pos")
        if pos is None:
            raise ValueError(f"pin {pname!r}: needs a 'pos'")
        layer_name = raw.get("layer")
        if layer_name is not None and str(layer_name) not in seen:
            raise ValueError(
                f"pin {pname!r}: layer {layer_name!r} is not in "
                "the project")
        parent_null = raw.get("parent_null") or raw.get("parent")
        if parent_null is not None \
                and str(parent_null) not in seen:
            raise ValueError(
                f"pin {pname!r}: parent_null {parent_null!r} is "
                "not in the project")
        pins.append({"name": pname, "guide": guide, "pos": pos,
                     "layer": str(layer_name) if layer_name else None,
                     "parent": str(parent_null) if parent_null
                     else None})

    # Parent references must resolve; a typo here would otherwise
    # silently unparent a part in AE.
    for item in layers + nulls:
        parent = item.get("parent")
        if parent is not None:
            if str(parent) == item["name"]:
                raise ValueError(
                    f"{item['name']!r} cannot be its own parent")
            if str(parent) not in seen:
                raise ValueError(
                    f"{item['name']!r}: parent {parent!r} is not "
                    "a layer or null in the project")
            item["parent"] = str(parent)

    controls = [(n, m, v) for n, m, v in CTRL_CONTROLS]
    overrides = project.get("controls") or {}
    if isinstance(overrides, list):
        overrides = {str(c["name"]): c.get("value", 0)
                     for c in overrides if isinstance(c, dict)
                     and c.get("name")}
    known = {n for n, _m, _v in controls}
    controls = [(n, m, overrides.get(n, v)) for n, m, v in controls]
    for cname, value in overrides.items():
        if cname not in known:
            controls.append((str(cname), "ADBE Slider Control",
                             value))
    for cname, _match, value in controls:
        _num(value, f"control {cname!r} value")

    return {"name": name, "width": width, "height": height,
            "fps": fps, "duration": duration,
            "base_folder": str(project.get("base_folder") or "."),
            "layers": layers, "nulls": nulls, "pins": pins,
            "chains": chains, "controls": controls}


def _parenting_order(items):
    """Topological order (parents before children) for the
    parenting pass, so world-position conversion in the JSX sees
    each parent's final transform.  Cycles raise ValueError."""
    by_name = {item["name"]: item for item in items}
    order, state = [], {}

    def visit(item, trail):
        mark = state.get(item["name"], 0)
        if mark == 2:
            return
        if mark == 1:
            raise ValueError(
                "parenting cycle: " + " -> ".join(
                    trail + [item["name"]]))
        state[item["name"]] = 1
        parent = item.get("parent")
        if parent in by_name:
            visit(by_name[parent], trail + [item["name"]])
        state[item["name"]] = 2
        order.append(item)

    for item in items:
        visit(item, [])
    return order


# --------------------------------------------------------------------
# expression builders (AE expressions are JavaScript)
# --------------------------------------------------------------------

def _ik_mid_expr(chain):
    """Position expression for the mid (elbow/knee) null.

    Solves the elbow in comp space from the root and target nulls
    (law of cosines), places it on the bend side, clamps the reach
    to the joint limits, then blends toward the rest elbow by
    stiffness (chain stiffness x CTRL_MASTER IK Stiffness).
    Converted into parent space when the null is parented."""
    return (
        f"// E's Char Rig two-bone IK (mid) -- chain "
        f"{_comment(chain['name'])}\n"
        "var C = thisComp.layer(\"CTRL_MASTER\");\n"
        f"var root = thisComp.layer({_js(chain['root'])});\n"
        f"var tgt = thisComp.layer({_js(chain['target'])});\n"
        "var R = root.toWorld([0, 0]);\n"
        "var T = tgt.toWorld([0, 0]);\n"
        f"var a = {_fmt(chain['len_a'])}, "
        f"b = {_fmt(chain['len_b'])};\n"
        "var dx = T[0] - R[0], dy = T[1] - R[1];\n"
        "var d = Math.sqrt(dx * dx + dy * dy);\n"
        f"d = Math.max({_fmt(chain['d_min'])}, "
        f"Math.min({_fmt(chain['d_max'])}, d));\n"
        "var ux = d > 0.001 ? dx / Math.sqrt(dx * dx + dy * dy) : 1;\n"
        "var uy = d > 0.001 ? dy / Math.sqrt(dx * dx + dy * dy) : 0;\n"
        "// distance from root to the elbow's projection on R->T\n"
        "var x = (a * a - b * b + d * d) / (2 * d);\n"
        "var h = Math.sqrt(Math.max(0, a * a - x * x));\n"
        f"var bend = {chain['bend']};\n"
        "var ex = R[0] + ux * x - uy * h * bend;\n"
        "var ey = R[1] + uy * x + ux * h * bend;\n"
        "// stiffness: 0 = full IK solve, 1 = rest elbow (rigid)\n"
        f"var stiff = Math.max(0, Math.min(1, "
        f"{_fmt(chain['stiffness'])}"
        " * C.effect(\"IK Stiffness\")(\"Slider\") / 100));\n"
        f"var restX = {_fmt(chain['mid_pos'][0])} + R[0] - "
        f"{_fmt(chain['root_pos'][0])};\n"
        f"var restY = {_fmt(chain['mid_pos'][1])} + R[1] - "
        f"{_fmt(chain['root_pos'][1])};\n"
        "var p = [ex + (restX - ex) * stiff, "
        "ey + (restY - ey) * stiff];\n"
        "thisLayer.parent ? thisLayer.parent.fromComp(p) : p;"
    )


def _ik_end_expr(chain):
    """Position expression for the end (wrist/ankle) null: it
    follows the chain's IK target null."""
    return (
        f"// E's Char Rig two-bone IK (end) -- chain "
        f"{_comment(chain['name'])}\n"
        f"var tgt = thisComp.layer({_js(chain['target'])});\n"
        "var p = tgt.toWorld([0, 0]);\n"
        "thisLayer.parent ? thisLayer.parent.fromComp(p) : p;"
    )


def _align_expr(chain, from_name, to_name, role):
    """Rotation expression aligning a joint null's +x axis with
    the segment to the next joint, so parts parented to it rotate
    with the limb.  Parent world rotation is subtracted."""
    return (
        f"// E's Char Rig two-bone IK ({role} rotation) -- chain "
        f"{_comment(chain['name'])}\n"
        f"var A = thisComp.layer({_js(from_name)}).toWorld([0, 0]);\n"
        f"var B = thisComp.layer({_js(to_name)}).toWorld([0, 0]);\n"
        "var ang = radiansToDegrees(Math.atan2(B[1] - A[1], "
        "B[0] - A[0]));\n"
        "if (thisLayer.parent) {\n"
        "  var p0 = thisLayer.parent.toWorld([0, 0]);\n"
        "  var p1 = thisLayer.parent.toWorld([100, 0]);\n"
        "  ang -= radiansToDegrees(Math.atan2(p1[1] - p0[1], "
        "p1[0] - p0[0]));\n"
        "}\n"
        "ang;"
    )


def _hair_expr(layer_name, index):
    """Rotation expression for a hair layer: damped sway from
    parent rotation velocity (fling) + wind/gust/turbulence +
    idle sine, trimmed by the CTRL_MASTER controls.  Analytic
    (stateless) like rig.py's spring: AE expressions have no
    memory between frames, so this is a spring-shaped sway, not
    a true simulation."""
    # Deterministic per-layer phase so strands do not move in
    # lockstep; derived from the name so re-exports match.
    phase = (sum((i + 1) * ord(c) for i, c in
                 enumerate(layer_name)) % 628) / 100.0
    return (
        f"// E's Char Rig hair physics -- {_comment(layer_name)}\n"
        "// Analytic spring/sway (expressions are stateless):\n"
        "// parent fling + wind + idle, trimmed by CTRL_MASTER.\n"
        "var C = thisComp.layer(\"CTRL_MASTER\");\n"
        "if (!C.effect(\"Hair Physics\")(\"Checkbox\")) { value; }"
        " else {\n"
        f"  var phase = {_fmt(phase + index * 0.37)};\n"
        "  var freq = C.effect(\"Master Freq\")(\"Slider\") / 100;\n"
        "  var amp = C.effect(\"Hair Sway\")(\"Slider\") / 100\n"
        "    * C.effect(\"Master Amp\")(\"Slider\") / 100;\n"
        "  var stiff = Math.max(0.1, "
        "C.effect(\"Hair Stiffness\")(\"Slider\") / 100);\n"
        "  var dt = thisComp.frameDuration;\n"
        "  var delay = Math.max(0, "
        "C.effect(\"Master Delay\")(\"Slider\")) * dt;\n"
        "  var t = Math.max(inPoint, time - delay);\n"
        "  // wind vector -> sideways push on the strand\n"
        "  var wdir = degreesToRadians("
        "C.effect(\"Wind Direction\")(\"Angle\"));\n"
        "  var seed = C.effect(\"Wind Seed\")(\"Slider\");\n"
        "  var turb = C.effect(\"Wind Turbulence\")(\"Slider\")"
        " / 100\n"
        "    * (Math.sin(t * 2.3 * freq + seed * 1.7 + phase)\n"
        "      + 0.5 * Math.sin(t * 5.1 * freq + seed * 3.1"
        " + phase)) / 1.5;\n"
        "  var gust = 1 + C.effect(\"Wind Gust\")(\"Slider\")"
        " / 100\n"
        "    * Math.sin(t * 1.7 * freq + phase) + turb;\n"
        "  var wind = C.effect(\"Wind Strength\")(\"Slider\")"
        " / 100\n"
        "    * Math.cos(wdir) * gust;\n"
        "  // fling: parent angular velocity lags the strand\n"
        "  var fling = 0;\n"
        "  if (thisLayer.parent) {\n"
        "    var r1 = thisLayer.parent.transform.rotation"
        ".valueAtTime(t);\n"
        "    var r0 = thisLayer.parent.transform.rotation"
        ".valueAtTime(Math.max(inPoint, t - dt));\n"
        "    fling = -(r1 - r0) * 0.6;\n"
        "  }\n"
        "  var idle = Math.sin(t * 3.1 * freq + phase) * 1.5\n"
        "    * C.effect(\"Idle Sway\")(\"Slider\") / 100;\n"
        "  var sway = (wind * 6 + idle) / stiff + fling;\n"
        "  value + sway * amp;\n"
        "}"
    )


# --------------------------------------------------------------------
# JSX generation
# --------------------------------------------------------------------

_JSX_HELPERS = r"""
    function findFolder(name) {
        for (var i = 1; i <= app.project.numItems; i++) {
            var item = app.project.item(i);
            if (item instanceof FolderItem && item.name === name) {
                return item;
            }
        }
        return app.project.items.addFolder(name);
    }
    var footageCache = {};
    function importFootage(relPath) {
        if (footageCache[relPath]) { return footageCache[relPath]; }
        var file = new File(BASE_FOLDER + "/" + relPath);
        if (!file.exists) {
            throw new Error("E's Char Rig: missing layer file " +
                file.fsName + " -- fix BASE_FOLDER at the top " +
                "of this script.");
        }
        var item = app.project.importFile(new ImportOptions(file));
        item.parentFolder = folder;
        footageCache[relPath] = item;
        return item;
    }
    function worldTransform(layer) {
        // World position/rotation/scale of a layer at rest,
        // walking the parent chain (anchor-aware).
        var pos = layer.transform.position.value;
        var anchor = layer.transform.anchorPoint.value;
        var rot = layer.transform.rotation.value;
        var scale = layer.transform.scale.value;
        if (!layer.parent) {
            return { pos: pos, rot: rot, scale: scale };
        }
        var pw = worldTransform(layer.parent);
        var dx = (pos[0] - anchor[0]) * pw.scale[0] / 100;
        var dy = (pos[1] - anchor[1]) * pw.scale[1] / 100;
        var rad = pw.rot * Math.PI / 180;
        return {
            pos: [pw.pos[0] + dx * Math.cos(rad) -
                      dy * Math.sin(rad),
                  pw.pos[1] + dx * Math.sin(rad) +
                      dy * Math.cos(rad)],
            rot: pw.rot + rot,
            scale: [pw.scale[0] * scale[0] / 100,
                    pw.scale[1] * scale[1] / 100]
        };
    }
    function setParentKeepWorld(layer, parent, compPos) {
        // Parent, then place at compPos: parenting in a script
        // keeps local values, so convert comp -> parent space
        // explicitly instead of letting the layer jump.
        layer.parent = parent;
        var pw = worldTransform(parent);
        var anchor = parent.transform.anchorPoint.value;
        var dx = compPos[0] - pw.pos[0];
        var dy = compPos[1] - pw.pos[1];
        var rad = -pw.rot * Math.PI / 180;
        var lx = (dx * Math.cos(rad) - dy * Math.sin(rad)) /
            (pw.scale[0] / 100) + anchor[0];
        var ly = (dx * Math.sin(rad) + dy * Math.cos(rad)) /
            (pw.scale[1] / 100) + anchor[1];
        layer.transform.position.setValue([lx, ly]);
    }
    function addControl(layer, matchName, name, value) {
        var fx = layer.property("ADBE Effect Parade")
            .addProperty(matchName);
        fx.name = name;
        fx.property(1).setValue(value);
        return fx;
    }
"""


def generate_ae_jsx(project):
    """Return ExtendScript source building ``project`` in AE.

    See the module docstring for the project dict shape and the
    guided-pin limitation.  Raises ``ValueError`` on duplicate
    names, unresolvable parents, parenting cycles, or a missing
    canvas -- problems that would otherwise fail silently in AE.
    """
    p = _normalise(project)
    lines = []
    add = lines.append
    add("// ====================================================")
    add(f"// E's Char Rig -- Send to After Effects: "
        f"{_comment(p['name'])}")
    add("// Generated by amvcharsplit.aeexport.generate_ae_jsx.")
    add("// Run inside After Effects: File > Scripts > Run")
    add("// Script File.  Builds the comp, layers, nulls,")
    add("// CTRL_MASTER controls, IK and hair expressions.")
    if p["pins"]:
        add("//")
        add("// PUPPET PINS (guided, manual step):")
        for chunk in _wrap(_PIN_HONESTY, 58):
            add(f"// {chunk}")
    add("// ====================================================")
    add("")
    add("// EDIT ME: folder holding the layer PNGs (the layer")
    add("// paths below are relative to this folder).")
    add(f"var BASE_FOLDER = {_js(p['base_folder'])};")
    add("")
    add("(function () {")
    add('    app.beginUndoGroup("E\'s Char Rig import");')
    add("    try {")
    for helper_line in _JSX_HELPERS.strip("\n").split("\n"):
        add("    " + helper_line if helper_line.strip()
            else "")
    add("")
    add(f"    var folder = findFolder({_js(p['name'])});")
    add(f"    var comp = app.project.items.addComp("
        f"{_js(p['name'] + '_RIGGED')}, {p['width']}, "
        f"{p['height']}, 1, {_fmt(p['duration'])}, "
        f"{_fmt(p['fps'])});")
    add("    comp.parentFolder = folder;")
    add("    var byName = {};")
    add("")

    add("    // ---- layers, back-to-front (each add lands on top)")
    for layer in p["layers"]:
        anchor = (layer["pivot"][0] - layer["offset"][0],
                  layer["pivot"][1] - layer["offset"][1])
        add(f"    var lyr = comp.layers.add(importFootage("
            f"{_js(layer['file'])}));")
        add(f"    lyr.name = {_js(layer['name'])};")
        add(f"    lyr.transform.anchorPoint.setValue("
            f"[{_fmt(anchor[0])}, {_fmt(anchor[1])}]);")
        add(f"    lyr.transform.position.setValue("
            f"[{_fmt(layer['pivot'][0])}, "
            f"{_fmt(layer['pivot'][1])}]);")
        add(f"    lyr.transform.opacity.setValue("
            f"{_fmt(layer['opacity'])});")
        add(f"    lyr.enabled = "
            f"{'true' if layer['visible'] else 'false'};")
        add(f"    byName[{_js(layer['name'])}] = lyr;")
    add("")

    add("    // ---- rig nulls (incl. CTRL_MASTER)")
    for null in p["nulls"]:
        add("    var nul = comp.layers.addNull();")
        add(f"    nul.name = {_js(null['name'])};")
        add(f"    nul.transform.position.setValue("
            f"[{_fmt(null['pos'][0])}, {_fmt(null['pos'][1])}]);")
        add(f"    byName[{_js(null['name'])}] = nul;")
    add("")
    add("    // ---- CTRL_MASTER controls")
    add('    var ctrl = byName["CTRL_MASTER"];')
    for cname, match, value in p["controls"]:
        add(f"    addControl(ctrl, {_js(match)}, {_js(cname)}, "
            f"{_fmt(value)});")
    add("")

    if p["pins"]:
        add("    // ---- guided puppet-pin markers (see header:")
        add("    // ExtendScript cannot create puppet pins, so")
        add("    // these guide nulls mark where to click)")
        for pin in p["pins"]:
            note = (f"Guided puppet pin for layer "
                    f"{pin['layer'] or '(unspecified)'}: select "
                    f"that layer, click this guide with the "
                    f"Puppet Pin tool, rename the pin to "
                    f"{pin['guide']}, then run the panel/rig "
                    f"wiring. {_PIN_HONESTY}")
            add("    var guide = comp.layers.addNull();")
            add(f"    guide.name = {_js(pin['guide'])};")
            add(f"    guide.transform.position.setValue("
                f"[{_fmt(pin['pos'][0])}, {_fmt(pin['pos'][1])}]);")
            add("    guide.guideLayer = true;")
            add("    guide.label = 2;  // yellow")
            add(f"    guide.comment = {_js(note)};")
            add(f"    byName[{_js(pin['guide'])}] = guide;")
        add("    var readme = comp.layers.addText("
            + _js("PUPPET PINS -- manual step\n" + _PIN_HONESTY
                  + "\nGuides: "
                  + ", ".join(pin["guide"] for pin in p["pins"])
                  + ". Delete this layer and the guides when "
                    "the pins are placed.")
            + ");")
        add('    readme.name = "README_PINS";')
        add("    readme.guideLayer = true;")
        add("    readme.transform.position.setValue([40, 40]);")
        add("")

    # Parenting pass, parents first.
    parented = [item for item in p["layers"] + p["nulls"]
                if item.get("parent")]
    pin_parented = [pin for pin in p["pins"] if pin.get("parent")]
    if parented or pin_parented:
        add("    // ---- parenting (world position preserved)")
        items = [{"name": item["name"], "parent": item["parent"],
                  "pos": item.get("pivot") or item.get("pos")}
                 for item in parented]
        for item in _parenting_order(items):
            add(f"    setParentKeepWorld(byName"
                f"[{_js(item['name'])}], byName"
                f"[{_js(item['parent'])}], "
                f"[{_fmt(item['pos'][0])}, "
                f"{_fmt(item['pos'][1])}]);")
        for pin in pin_parented:
            add(f"    setParentKeepWorld(byName"
                f"[{_js(pin['guide'])}], byName"
                f"[{_js(pin['parent'])}], "
                f"[{_fmt(pin['pos'][0])}, {_fmt(pin['pos'][1])}]);")
        add("")

    if p["chains"]:
        add("    // ---- two-bone IK (drag the IK_*_TARGET nulls)")
        for chain in p["chains"]:
            add(f"    // chain {_comment(chain['name'])}: "
                f"root={_comment(chain['root'])} "
                f"mid={_comment(chain['mid'])} "
                f"end={_comment(chain['end'])} "
                f"bend={chain['bend']} "
                f"stiffness={_fmt(chain['stiffness'])}")
            add(f"    byName[{_js(chain['mid'])}].transform"
                f".position.expression = "
                f"{_js(_ik_mid_expr(chain))};")
            add(f"    byName[{_js(chain['end'])}].transform"
                f".position.expression = "
                f"{_js(_ik_end_expr(chain))};")
            add(f"    byName[{_js(chain['root'])}].transform"
                f".rotation.expression = "
                f"{_js(_align_expr(chain, chain['root'], chain['mid'], 'root'))};")
            add(f"    byName[{_js(chain['mid'])}].transform"
                f".rotation.expression = "
                f"{_js(_align_expr(chain, chain['mid'], chain['end'], 'mid'))};")
            add(f"    byName[{_js(chain['end'])}].transform"
                f".rotation.expression = "
                f"{_js(_align_expr(chain, chain['mid'], chain['end'], 'end'))};")
        add("")

    hair_layers = [(i, layer) for i, layer in enumerate(p["layers"])
                   if layer["hair"]]
    if hair_layers:
        add("    // ---- hair physics (CTRL_MASTER trimmed)")
        for i, layer in hair_layers:
            add(f"    byName[{_js(layer['name'])}].transform"
                f".rotation.expression = "
                f"{_js(_hair_expr(layer['name'], i))};")
        add("")

    add("    comp.openInViewer();")
    add("    } finally {")
    add("        app.endUndoGroup();")
    add("    }")
    add("})();")
    add("")
    return "\n".join(lines)


def _wrap(text, width):
    words, lines, current = text.split(), [], ""
    for word in words:
        if current and len(current) + 1 + len(word) > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return lines


# --------------------------------------------------------------------
# writing an export folder
# --------------------------------------------------------------------

def _save_png(image, dest, name):
    if isinstance(image, (str, os.PathLike)):
        if not os.path.isfile(image):
            raise ValueError(
                f"layer {name!r}: image file not found: {image}")
        shutil.copyfile(image, dest)
    elif isinstance(image, Image.Image):
        image.convert("RGBA").save(dest)
    else:
        arr = np.asarray(image)
        if arr.ndim != 3 or arr.shape[2] not in (3, 4):
            raise ValueError(
                f"layer {name!r}: image must be a PIL Image, an "
                f"HxWx3/HxWx4 array, or a PNG path, got shape "
                f"{arr.shape}")
        if arr.dtype != np.uint8:
            arr = np.clip(np.rint(arr.astype(np.float64)
                                  * (255.0 if arr.max() <= 1.0
                                     else 1.0)), 0, 255
                          ).astype(np.uint8)
        Image.fromarray(arr).convert("RGBA").save(dest)


def write_ae_export(dir, project, layer_images=None):
    """Write a complete AE export folder.

    Creates ``dir/layers/*.png`` from ``layer_images`` (a dict of
    layer name -> PIL Image / numpy array / PNG path, or a list
    aligned with ``project["layers"]``; layers without an entry
    fall back to copying their existing ``file`` path), plus
    ``dir/rig.json`` (the project, with layer files rewritten to
    the exported relative paths) and ``dir/SendToAE.jsx`` (with
    ``BASE_FOLDER`` set to ``dir``'s absolute path, editable at
    the top of the script).

    Returns ``{"dir": ..., "jsx": ..., "rig_json": ...,
    "layers": [png paths in layer order]}``.
    """
    if not isinstance(project, dict):
        raise ValueError(f"project must be a dict, got "
                         f"{type(project).__name__}")
    layers = project.get("layers") or []
    if isinstance(layer_images, (list, tuple)):
        if len(layer_images) != len(layers):
            raise ValueError(
                f"layer_images list has {len(layer_images)} "
                f"entries for {len(layers)} layers")
        images = {str(layer.get("name")): image
                  for layer, image in zip(layers, layer_images)}
    else:
        images = dict(layer_images or {})

    out_dir = os.path.abspath(str(dir))
    layers_dir = os.path.join(out_dir, "layers")
    os.makedirs(layers_dir, exist_ok=True)

    exported = copy.deepcopy(project)
    png_paths, used = [], set()
    for i, layer in enumerate(exported.get("layers") or []):
        name = str(layer.get("name") or f"Layer {i + 1}")
        existing = layer.get("file")
        if existing:
            filename = os.path.basename(str(existing))
            if not filename.lower().endswith(".png"):
                filename = _safe_filename(
                    os.path.splitext(filename)[0]) + ".png"
        else:
            filename = (f"{i + 1:03d}_"
                        f"{_safe_filename(name)}.png")
        if filename in used:
            filename = f"{i + 1:03d}_{filename}"
        used.add(filename)
        dest = os.path.join(layers_dir, filename)
        image = images.get(name)
        if image is None:
            if existing and os.path.isfile(str(existing)):
                image = str(existing)
            else:
                raise ValueError(
                    f"layer {name!r}: no image in layer_images "
                    "and no existing file to copy")
        _save_png(image, dest, name)
        layer["file"] = f"layers/{filename}"
        png_paths.append(dest)

    exported["base_folder"] = out_dir
    # rig.json is the project as data: tuples become lists, and
    # anything non-JSON (shouldn't happen) degrades to its repr
    # rather than failing the whole export.
    rig = json.loads(json.dumps(exported, default=str))
    rig_path = os.path.join(out_dir, "rig.json")
    with open(rig_path, "w", encoding="utf-8") as fh:
        json.dump(rig, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    jsx_path = os.path.join(out_dir, "SendToAE.jsx")
    with open(jsx_path, "w", encoding="utf-8") as fh:
        fh.write(generate_ae_jsx(exported))
    return {"dir": out_dir, "jsx": jsx_path,
            "rig_json": rig_path, "layers": png_paths}
