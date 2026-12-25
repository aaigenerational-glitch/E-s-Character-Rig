"""Per-layer crop QA sheet v2 (audit A15).

John judges a split by per-layer bbox crops, never by recomposition
or layer count -- but the plain contact sheet hides exactly the
defects he is looking for: detached debris blends into the piece,
specks are invisible at thumbnail scale, an empty or 1px section
looks like a blank cell, and a missing part is not on the sheet at
all.  This tool renders every layer's bbox crop from a stored
result folder with the defects made visible:

- component colouring: the main mass keeps its colours, attached
  secondary components are tinted from a palette, detached
  components (qa gate 9's rule: bbox clear of the main mass by
  more than max(10, 2% of canvas)) are tinted red and outlined,
  specks (<=5px) are tinted magenta;
- badges per layer: EMPTY (0 claimed px), TINY (<=2px), MISSING
  FILE / NOT A FILE / UNREADABLE / WRONG SIZE / NO ALPHA (an
  unusable plate is excluded from the pixel counts, never judged
  as a clean piece -- loop cycle 5189), UNKNOWN SECTION (a
  user-combined / lookalike layer outside the taxonomy, on a
  usable plate -- never a clean piece, loop cycle 5274),
  COMBINED LAYER (a join recorded under a known name, gate
  10's joined test -- loop cycle 5282), DANGLING PARENT,
  DUPLICATE NAME, component
  count, detached share, and FOREIGN when the stored qa.json
  fail flags name the layer for purity/dominant/contamination
  (the badge comes from stored QA; this tool does not recompute
  colour families, and the red outlines are detached components,
  where foreign fragments usually sit -- not a fresh cluster
  analysis);
- a header naming the QA verdict, fail-flag count, and every
  missing part parsed from the omission-gate flags, so absence is
  on the sheet instead of invisible.

Claimed pixels are alpha > 12, QA's line.  Nothing in the result
folder is modified; the sheet is written where the caller says.

``python -m amvcharsplit crop-sheet <result_dir> [--out PNG]
[--json] [--cols N]``
"""
import ast
import json
import os
import re

from .taxonomy import (canonical_layer_name, parse_layer_name,
                       resolve_reference)

CLAIM_ALPHA = 12          # QA's claimed-pixel line
SPECK_MAX_PX = 5          # gate 9 speck definition
TINY_MAX_PX = 2           # A4 tiny-feature line
_FOREIGN_WORDS = ("purity", "dominant colour", "contamination",
                  "foreign", "not hair at all", "not white")
_MISSING_RE = re.compile(
    r"^(?:(front|back|side|view [0-9]+): )?(.+?)"
    r" missing(?: or empty)?:")
# Loop cycle 5246: flag-to-layer attribution was a literal
# startswith on the layer name after stripping a "front: " style
# prefix, but sheet QA names per-view hosts by their BASE name
# behind that prefix ("side: back hair: ...") while the manifest
# layer is "side back hair" -- so the stored sheet's crop sheet
# attached 0 of its 39 fail flags to any layer (26 sheet-like
# stored dirs: 7 attachments for 1,204 flags), and no FOREIGN
# badge ever showed on a sheet crop.  The same literal check
# attached a piece flag to its base ("back hair piece 04: ..."
# starts with "back hair "), missed capitalised pre-A11 layers
# and canonical omission/pair hosts ("ears-r missing" for an
# "ear-r" layer, "iris-l" for "iris-l (full circle)"), and never
# attached the second party of a double-cover / piece-overlap /
# asymmetry flag.  Attribution now resolves the layer through
# the taxonomy: full, canonical and alias spellings, view-scoped
# base spellings behind a matching "view: " prefix, identity
# boundaries (a piece/full-circle/twin continuation is a
# different section), and second-party hosts.
# Attached secondary components, cycled.  Detached/speck colours are
# fixed so the legend never changes meaning.
_PALETTE = ((70, 140, 255), (60, 200, 120), (255, 170, 40),
            (180, 90, 255), (40, 210, 210), (255, 110, 180))
_DETACHED_RGB = (235, 45, 45)
_SPECK_RGB = (255, 0, 200)


def _load(result_dir):
    out = {"dir": result_dir, "problems": []}
    for key, fname in (("manifest", "manifest.json"), ("qa", "qa.json")):
        try:
            with open(os.path.join(result_dir, fname)) as f:
                out[key] = json.load(f)
        except (OSError, ValueError) as e:
            out[key] = None
            out["problems"].append(f"{fname} unreadable: {e}")
            continue
        # Loop cycle 5189: a manifest/qa that parses but is not an
        # object crashed the sheet on .get() -- the inspection tool
        # run BECAUSE a result looks broken must name the shape
        # instead (mirror of ae-check, cycle 5180).
        if not isinstance(out[key], dict):
            out["problems"].append(
                f"{fname} is not a JSON object (got "
                f"{type(out[key]).__name__}); it is not a split "
                f"result {key} -- re-split, or restore the "
                f"original {fname}")
            out[key] = None
    return out


def _canvas_size(manifest, problems):
    """(width, height) positive ints, or None (named problem)."""
    canvas = manifest.get("canvas")
    size = None
    if isinstance(canvas, dict):
        vals = []
        for key in ("width", "height"):
            v = canvas.get(key)
            if isinstance(v, bool) or not isinstance(v, (int, float)) \
                    or not float(v).is_integer() or v <= 0:
                vals = None
                break
            vals.append(int(v))
        if vals:
            size = tuple(vals)
    elif isinstance(canvas, (list, tuple)) and len(canvas) == 2 and all(
            isinstance(v, int) and not isinstance(v, bool) and v > 0
            for v in canvas):
        size = tuple(canvas)
    if size is None:
        problems.append(
            "manifest canvas missing or not a positive-integer "
            "size; layer plates cannot be checked against the "
            "canvas (wrong-size plates would read as clean)")
    return size


def _missing_parts(fail_flags):
    """Omission-gate flags -> ['front face', 'side iris', ...]."""
    missing = []
    for flag in fail_flags or []:
        m = _MISSING_RE.match(flag if isinstance(flag, str) else "")
        if m:
            label = f"{m.group(1)} {m.group(2)}" if m.group(1) \
                else m.group(2)
            if label not in missing:
                missing.append(label)
    return missing


# Alias spellings QA flag hosts use for a canonical base
# (omission gate: "ears-r missing"; pair gate: canonical
# "ear-l"; the garment word "skirt" for bottomwear).
_FLAG_ALIASES = {"ear": "ears", "bottomwear": "skirt",
                 "leg": "legs"}


def _host_spellings(name):
    """(view_label, full_spellings, base_spellings) for a layer.

    Full spellings name the layer as a flag host on its own
    ("side back hair", "Hair strand 01" canonicalised); base
    spellings name it behind a matching "side: " sheet prefix
    ("back hair").  An _inpainted twin keeps only its exact
    spellings -- it is not the part, so a part flag must not
    attach to it -- while a "(full circle)" iris also answers
    to the canonical sided host the omission/pair gates use.
    """
    low = " ".join(name.lower().split())
    full = {low}
    view = None
    m = re.match(r"^(view [0-9]+) (.+)$", low)
    if m and parse_layer_name(m.group(2))["base"] is not None:
        view, rest = m.group(1), m.group(2)
        base_spellings = {rest}
        parsed = parse_layer_name(rest)
    else:
        parsed = parse_layer_name(name)
        view = parsed["view"]
        rest = low[len(view) + 1:] if view else low
        base_spellings = {rest}
        full.add(canonical_layer_name(name))
    if parsed["base"] is not None and not parsed["inpainted"]:
        bases = {parsed["base"]}
        if parsed["base"] in _FLAG_ALIASES:
            bases.add(_FLAG_ALIASES[parsed["base"]])
        for base in bases:
            host = base
            if parsed["side"]:
                host += f"-{parsed['side']}"
            if parsed["piece"] is not None:
                base_spellings.add(
                    f"{host} piece {parsed['piece']:02d}")
                base_spellings.add(
                    f"{host} {parsed['piece']:02d}")
            else:
                base_spellings.add(host)
                if parsed["full_circle"]:
                    base_spellings.add(f"{host} (full circle)")
    if view:
        full |= {f"{view} {s}" for s in base_spellings}
    else:
        full |= base_spellings
    return view, full, base_spellings


# What may follow a host spelling without continuing the
# layer's identity: "back hair:" / "back hair contains" name
# back hair, "back hair piece 04:" / "hair strand 04:" /
# "iris-l (full circle):" / "leg-l/leg-r" name a different
# section (or, for the slash pair, both sections -- handled
# as a pair host below).
_IDENTITY_CONTINUATION = re.compile(
    r"^(?: piece [0-9]+| [0-9]+| \(full circle\)|_inpainted"
    r"|-[lr](?![a-z])| (?:hair|base|strand)(?![a-z]))")


def _host_at(body, spellings):
    """True when body starts with a host spelling at an
    identity boundary (or as the first half of a slash pair
    host, "leg-l/leg-r missing")."""
    for host in spellings:
        if body.startswith(host):
            rest = body[len(host):]
            if rest.startswith("/") and " missing" in rest:
                return True
            if not rest or rest[0] in ": " and not \
                    _IDENTITY_CONTINUATION.match(rest):
                return True
    return False


def _is_unknown_name(name):
    """True when the name is outside the taxonomy.

    A user-combined layer ("front hair combined"), a bare
    "hair", or a lookalike is not a section John can judge as
    one piece -- hair and body are never one section.  A
    "view N" sheet label of a known section is that section
    (the _host_spellings rule), and scene plates / known
    _inpainted twins parse known, so none of those badge.
    """
    low = " ".join(name.lower().split())
    m = re.match(r"^view [0-9]+ (.+)$", low)
    if m and parse_layer_name(m.group(1))["base"] is not None:
        return False
    return parse_layer_name(name)["base"] is None


def _joined_badge(rec):
    """COMBINED LAYER badge for a joined piece, or None.

    Loop cycle 5282, mirror of strict QA gate 10 (5276) /
    aeplan (5281) on the sheet John inspects crops from: an
    unknown combined name badged UNKNOWN SECTION (5274), but
    a join recorded under a KNOWN name -- "front hair"
    combined_from front+back hair, or kind "combined" --
    read "clean" as that section (stored probe: "face"
    combined_from face+neck, badges []), unless a fresh
    stored QA flag happened to attach.  Gate 10's joined
    test: several distinct constituents, or kind "combined"
    without a single constituent.  A single-constituent
    combine is a rename, not a join, and stays clean.  An
    unknown joined layer carries both badges, as gate 10
    names both reasons."""
    constituents = rec.get("combined_from")
    joined = (isinstance(constituents, list)
              and len({repr(c) for c in constituents}) > 1) \
        or (rec.get("kind") == "combined"
            and not (isinstance(constituents, list)
                     and len(constituents) == 1))
    if not joined:
        return None
    src = (f" of {constituents}"
           if isinstance(constituents, list) and constituents
           else "")
    return (f"COMBINED LAYER{src} -- a joined piece, "
            f"not its own section")


# Gate 10's unknown/combined-section flag (loop cycle 5276)
# writes its host as a quoted repr ("'front hair combined':
# unknown section ..."), so the bare-spelling host check
# below never attached it to the layer it names -- the cell
# badged UNKNOWN SECTION but carried no QA flag.  The quoted
# host is recovered with literal_eval and must equal one of
# the layer's spellings exactly; constituents named later in
# a combined flag are source pieces, not the shipped layer,
# so they never attach.
_QUOTED_SECTION_HOST = re.compile(
    r"^('(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"): "
    r"(?:unknown section \(combined/lookalike name, pixels "
    r"unaccounted\)|combined layer(?: of | -- a joined piece))")


def _quoted_section_host(body, spellings):
    m = _QUOTED_SECTION_HOST.match(body)
    if not m:
        return False
    try:
        host = ast.literal_eval(m.group(1))
    except (SyntaxError, ValueError):
        return False
    return isinstance(host, str) and \
        " ".join(host.lower().split()) in spellings


def _layer_flags(name, fail_flags):
    """Stored fail flags naming this layer.

    Sheet per-view flags ("side: back hair: ...") attach to
    the matching view's layer ("side back hair") only; a bare
    layer also answers to a prefixed flag naming its base
    (crop-sheet run on a per-view folder against the sheet
    qa.json).  Second parties attach too: "a and b
    double-cover", "a and b: piece bboxes overlap",
    "asymmetry: a Npx vs b Mpx", "one-sided pair: a exists",
    and the second half of a slash pair host.
    """
    if not isinstance(name, str) or not name.strip():
        return []
    view, full, base_spellings = _host_spellings(name)
    hits = []
    for flag in fail_flags or []:
        if not isinstance(flag, str):
            continue
        body = " ".join(flag.lower().split())
        spellings = full
        m = re.match(r"^(front|back|side|view [0-9]+): (.+)$",
                     body)
        if m and not _host_at(body, full):
            label, rest = m.group(1), m.group(2)
            if view is not None and label != view:
                continue
            body, spellings = rest, base_spellings
        if _host_at(body, spellings) or \
                _quoted_section_host(body, spellings | full):
            hits.append(flag)
            continue
        # Second parties, only in the flag shapes that name
        # one -- a bare " and "/" / " search would attach
        # prose ("face and topwear present...", "(bottomwear/
        # footwear/topwear 6%)") to layers the flag is not
        # about.
        second = False
        for host in spellings:
            if f" and {host} double-cover" in body or \
                    f" and {host}: piece bboxes overlap" in body:
                second = True
            elif body.startswith("asymmetry: ") and (
                    body.startswith(f"asymmetry: {host} ")
                    or f" vs {host} " in body):
                second = True
            elif body == f"one-sided pair: {host} exists, " \
                    "its pair does not":
                second = True
            elif re.match(rf"^[^ ]+/{re.escape(host)}"
                          r" missing(?: or empty)?:", body):
                second = True
        if second:
            hits.append(flag)
    return hits


def _analyse_layer(result_dir, rec, names, name_counts, fail_flags,
                   canvas_max, canvas_size=None):
    """One layer's crop evidence: counts, badges, component map.

    The component label map is returned for rendering and stripped
    from the JSON report by the caller.
    """
    import numpy as np

    raw_name = rec.get("name")
    name = raw_name if isinstance(raw_name, str) and raw_name \
        else "(unnamed)"
    info = {"name": name, "file": rec.get("file"),
            "parent": rec.get("parent"), "badges": [],
            "qa_fail_flags": _layer_flags(name, fail_flags)}
    if name_counts.get(name, 0) > 1:
        info["badges"].append("DUPLICATE NAME")
    parent = rec.get("parent")
    # Parent references resolve through the taxonomy
    # (cycle 5254): "Face" recorded for the emitted "face"
    # is that parent, not a DANGLING PARENT badge on the
    # crop John inspects.
    if parent and (not isinstance(parent, str)
                   or resolve_reference(
                       parent, {n: n for n in names})[0]
                   is None):
        info["badges"].append(f"DANGLING PARENT ({parent})")
    if any(any(w in f for w in _FOREIGN_WORDS)
           for f in info["qa_fail_flags"]):
        info["badges"].append("FOREIGN (stored QA)")

    def _unusable(badge):
        info["badges"].append(badge)
        info.update(pixels=None, components=None, detached_px=None,
                    detached_share=None, detached_components=None,
                    specks=None)
        return info, None

    rel = rec.get("file")
    if not isinstance(rel, str) or not rel:
        return _unusable("MISSING FILE")
    path = os.path.join(result_dir, rel)
    if not os.path.exists(path):
        return _unusable("MISSING FILE")
    if not os.path.isfile(path):
        # A folder where the PNG should be is not "missing" -- it
        # is the corrupt-copy shape ae-check/QA name (5184/5188).
        return _unusable("NOT A FILE")
    try:
        from PIL import Image
        with Image.open(path) as opened:
            size, mode = opened.size, opened.mode
            has_alpha = mode in ("RGBA", "LA", "PA") or \
                "transparency" in opened.info
            opened.load()   # header alone passes a truncated PNG
            img = opened.convert("RGBA")
    except Exception:
        return _unusable("UNREADABLE")
    # Loop cycle 5189: this sheet is what John inspects per-layer
    # crops from, but a bare convert("RGBA") judged an alpha-less
    # flattened export as a clean full-canvas piece (14400px,
    # "clean") and a wrong-size thumbnail in its own coordinates
    # against the canvas bbox -- the two shapes ae-check (5184)
    # and strict QA (5188) already refuse to judge.  Badge them
    # and exclude them from the pixel counts; the remaining
    # layers are still inspected.
    unusable = False
    if canvas_size is not None and size != canvas_size:
        info["badges"].append(
            f"WRONG SIZE ({size[0]}x{size[1]}, canvas "
            f"{canvas_size[0]}x{canvas_size[1]})")
        unusable = True
    if not has_alpha:
        info["badges"].append(f"NO ALPHA (mode {mode})")
        unusable = True
    if unusable:
        info.update(pixels=None, components=None, detached_px=None,
                    detached_share=None, detached_components=None,
                    specks=None)
        return info, None

    # Loop cycle 5274 (mirror of cel-complete 5273 / edge-clean
    # 5272): an unknown layer -- user-combined "front hair
    # combined", bare "hair", a lookalike, an unknown
    # _inpainted twin -- carried no badge of its own, so a
    # single-mass combined layer read "clean" on the very sheet
    # John inspects per-layer crops from (both stored sheet
    # combine proofs badged only "2 COMPONENTS").  Badge it on
    # the usable plate only: an unusable unknown plate is
    # already severe for its plate and is not named twice.
    # Every duplicate cell badges -- each crop is inspected.
    if _is_unknown_name(name):
        info["badges"].append(
            "UNKNOWN SECTION (combined/lookalike, "
            "pixels unaccounted)")
    # Loop cycle 5282: a join under a known name badges too
    # (see _joined_badge), on the usable plate only, like
    # UNKNOWN SECTION above -- an unusable joined plate is
    # already severe for its plate.  Every duplicate cell
    # badges.
    joined_badge = _joined_badge(rec)
    if joined_badge:
        info["badges"].append(joined_badge)

    alpha = np.asarray(img)[:, :, 3]
    mask = alpha > CLAIM_ALPHA
    pixels = int(mask.sum())
    info["pixels"] = pixels
    if pixels == 0:
        info["badges"].append("EMPTY")
    elif pixels <= TINY_MAX_PX:
        info["badges"].append(f"TINY ({pixels}px)")

    import cv2
    n, labels, stats, _cents = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), 8)
    comps = []
    for i in range(1, n):
        comps.append({"id": i, "area": int(stats[i, cv2.CC_STAT_AREA]),
                      "bbox": [int(stats[i, cv2.CC_STAT_LEFT]),
                               int(stats[i, cv2.CC_STAT_TOP]),
                               int(stats[i, cv2.CC_STAT_LEFT]
                                   + stats[i, cv2.CC_STAT_WIDTH]),
                               int(stats[i, cv2.CC_STAT_TOP]
                                   + stats[i, cv2.CC_STAT_HEIGHT])]})
    info["components"] = len(comps)
    info["specks"] = sum(1 for c in comps if c["area"] <= SPECK_MAX_PX)
    detached_px = detached_n = 0
    kinds = {}          # component id -> main/attached/detached/speck
    if comps:
        main = max(comps, key=lambda c: c["area"])
        margin = max(10.0, 0.02 * canvas_max)   # qa gate 9's rule
        mb = main["bbox"]
        for c in comps:
            if c is main:
                kinds[c["id"]] = "main"
                continue
            b = c["bbox"]
            touches = not (b[2] < mb[0] - margin or b[0] > mb[2] + margin
                           or b[3] < mb[1] - margin
                           or b[1] > mb[3] + margin)
            if c["area"] <= SPECK_MAX_PX:
                kinds[c["id"]] = "speck"
            elif touches:
                kinds[c["id"]] = "attached"
            else:
                kinds[c["id"]] = "detached"
            if not touches:
                detached_px += c["area"]
                detached_n += 1
    info["detached_px"] = detached_px
    info["detached_components"] = detached_n
    info["detached_share"] = (detached_px / pixels) if pixels else 0.0
    if detached_n:
        info["badges"].append(
            f"DETACHED {info['detached_share']:.0%} ({detached_n})")
    if info["specks"] and pixels > TINY_MAX_PX:
        # A tiny layer IS a speck; badging it twice is noise.  The
        # count stays in the report either way.
        info["badges"].append(f"SPECKS {info['specks']}")
    if len(comps) > 1:
        info["badges"].append(f"{len(comps)} COMPONENTS")
    render = {"img": img, "labels": labels, "kinds": kinds,
              "comps": comps, "bbox": rec.get("bbox")}
    return info, render


def build_crop_report(result_dir):
    """Report dict + per-layer render data (not JSON-safe)."""
    loaded = _load(result_dir)
    manifest = loaded["manifest"] or {}
    qa = loaded["qa"] or {}
    raw_layers = manifest.get("layers")
    if raw_layers is not None and not isinstance(raw_layers, list):
        loaded["problems"].append(
            "manifest layers is not a list of layer objects; "
            "no layers can be inspected")
        raw_layers = []
    records = [r for r in raw_layers or []
               if isinstance(r, dict)]
    names = {r.get("name") for r in records
             if isinstance(r.get("name"), str)}
    name_counts = {}
    for r in records:
        if isinstance(r.get("name"), str):
            name_counts[r.get("name")] = \
                name_counts.get(r.get("name"), 0) + 1
    fail_flags = qa.get("fail_flags")
    if fail_flags is None:
        fail_flags = manifest.get("qa_fail_flags")
    if fail_flags is None:
        fail_flags = []
    elif not isinstance(fail_flags, list):
        # A string fail_flags iterated character by character:
        # 15 "flags", no missing parts, every layer clean.
        loaded["problems"].append(
            "qa fail_flags is not a list; stored QA flags "
            "cannot be shown on this sheet")
        fail_flags = []
    canvas_size = _canvas_size(manifest, loaded["problems"]) \
        if manifest else None
    canvas_max = max(canvas_size) if canvas_size else 0

    layers, renders = [], []
    for rec in records:
        info, render = _analyse_layer(
            result_dir, rec, names, name_counts, fail_flags,
            canvas_max or 1, canvas_size)
        layers.append(info)
        renders.append(render)
    report = {
        "result_dir": result_dir,
        "problems": loaded["problems"],
        "verdict": qa.get("verdict") or manifest.get("qa_verdict"),
        "fail_flags": len(fail_flags),
        "missing_parts": _missing_parts(fail_flags),
        "layers": layers,
    }
    return report, renders


def format_report(report):
    lines = [f"crop QA sheet for {report['result_dir']}: "
             f"{len(report['layers'])} layers, QA verdict "
             f"{report['verdict']}, {report['fail_flags']} fail flags"]
    for problem in report["problems"]:
        lines.append(f"PROBLEM: {problem}")
    if report["missing_parts"]:
        lines.append("MISSING PARTS: "
                     + ", ".join(report["missing_parts"]))
    for layer in report["layers"]:
        badges = "; ".join(layer["badges"]) or "clean"
        px = layer["pixels"]
        lines.append(f"{layer['name']}: "
                     f"{'?' if px is None else px}px -- {badges}")
    return "\n".join(lines)


def _render_cell(render, thumb):
    """Bbox crop with component colouring, thumb-sized RGB image."""
    import numpy as np
    from PIL import Image, ImageDraw

    img, labels, kinds = render["img"], render["labels"], render["kinds"]
    bbox = render["bbox"]
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4 and all(
            isinstance(v, (int, float))
            and not isinstance(v, bool) for v in bbox):
        x0 = max(0, int(bbox[0]) - 2)
        y0 = max(0, int(bbox[1]) - 2)
        x1 = min(img.width, int(bbox[2]) + 2)
        y1 = min(img.height, int(bbox[3]) + 2)
    else:
        x0 = y0 = 0
        x1, y1 = img.width, img.height
    if x1 <= x0 or y1 <= y0:            # empty layer: whole canvas
        x0 = y0 = 0
        x1, y1 = img.width, img.height
    crop = np.asarray(img)[y0:y1, x0:x1].astype(np.float32)
    lab = labels[y0:y1, x0:x1]
    out = np.full((y1 - y0, x1 - x0, 3), 242.0, np.float32)
    claimed = crop[:, :, 3] > CLAIM_ALPHA
    out[claimed] = crop[:, :, :3][claimed]
    attached_ids = [i for i, k in kinds.items() if k == "attached"]
    for pos, cid in enumerate(attached_ids):
        m = lab == cid
        tint = np.array(_PALETTE[pos % len(_PALETTE)], np.float32)
        out[m] = 0.45 * out[m] + 0.55 * tint
    for cid, kind in kinds.items():
        if kind in ("detached", "speck"):
            tint = np.array(_DETACHED_RGB if kind == "detached"
                            else _SPECK_RGB, np.float32)
            m = lab == cid
            out[m] = 0.25 * out[m] + 0.75 * tint
    cell = Image.fromarray(out.clip(0, 255).astype(np.uint8))
    # Outline detached components at crop scale, before thumbnailing
    # shrinks a 3px fragment to nothing.
    draw = ImageDraw.Draw(cell)
    for c in render["comps"]:
        if kinds.get(c["id"]) == "detached":
            b = c["bbox"]
            draw.rectangle([b[0] - x0 - 1, b[1] - y0 - 1,
                            b[2] - x0, b[3] - y0],
                           outline=_DETACHED_RGB, width=1)
    cell.thumbnail((thumb, thumb), Image.NEAREST)
    return cell


def write_crop_qa_sheet(result_dir, out_path, cols=4, thumb=200):
    """Write the sheet PNG; return the report dict."""
    from PIL import Image, ImageDraw

    if isinstance(cols, bool) or not isinstance(cols, int) \
            or cols < 1:
        raise ValueError(f"cols must be a positive integer, "
                         f"got {cols!r}")
    if isinstance(thumb, bool) or not isinstance(thumb, int) \
            or thumb < 8:
        raise ValueError(f"thumb must be an integer >= 8, "
                         f"got {thumb!r}")
    report, renders = build_crop_report(result_dir)
    layers = report["layers"]
    rows = max(1, -(-len(layers) // cols))
    label_h = 42
    header_lines = [
        f"{os.path.basename(os.path.abspath(result_dir))} -- "
        f"{len(layers)} layers, QA {report['verdict']}, "
        f"{report['fail_flags']} fail flags",
        "red = detached debris (outlined), magenta = speck <=5px, "
        "tinted = attached secondary component",
    ]
    if report["missing_parts"]:
        header_lines.append("MISSING: "
                            + ", ".join(report["missing_parts"]))
    for problem in report["problems"]:
        header_lines.append(f"PROBLEM: {problem}")
    header_h = 14 * len(header_lines) + 8
    width = cols * (thumb + 6) + 6
    height = header_h + rows * (thumb + label_h + 6) + 6
    sheet = Image.new("RGB", (width, height), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    for i, line in enumerate(header_lines):
        draw.text((8, 6 + i * 14), line[:150],
                  fill=(255, 120, 120) if line.startswith(
                      ("MISSING", "PROBLEM")) else (255, 255, 255))
    for idx, (layer, render) in enumerate(zip(layers, renders)):
        cx = 6 + (idx % cols) * (thumb + 6)
        cy = header_h + (idx // cols) * (thumb + label_h + 6)
        severe = bool(layer["qa_fail_flags"]) or any(
            b.startswith(("EMPTY", "MISSING", "UNREADABLE",
                          "NOT A FILE", "WRONG SIZE", "NO ALPHA",
                          "UNKNOWN SECTION", "COMBINED LAYER"))
            for b in layer["badges"])
        border = (220, 60, 60) if severe else (
            (230, 170, 40) if layer["badges"] else (90, 90, 90))
        draw.rectangle([cx, cy, cx + thumb - 1, cy + thumb - 1],
                       fill=(242, 242, 242), outline=border, width=2)
        if render is None:
            draw.text((cx + 6, cy + 6), "(no usable plate)",
                      fill=(180, 40, 40))
        else:
            cell = _render_cell(render, thumb - 4)
            sheet.paste(cell, (cx + (thumb - cell.width) // 2,
                               cy + (thumb - cell.height) // 2))
        draw = ImageDraw.Draw(sheet)
        px = layer["pixels"]
        draw.text((cx + 2, cy + thumb + 3),
                  f"{layer['name']} ({'?' if px is None else px}px)"[:38],
                  fill=(255, 255, 255))
        badge_text = "; ".join(layer["badges"]) or "clean"
        # ~36 chars fit a 200px cell in the default font.
        for j in range(2):
            chunk = badge_text[j * 36:(j + 1) * 36]
            if chunk:
                draw.text((cx + 2, cy + thumb + 17 + j * 12), chunk,
                          fill=(255, 170, 120) if layer["badges"]
                          else (150, 220, 150))
    sheet.save(out_path)
    return report
