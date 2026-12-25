"""Front / side / back view pipeline (John 2026-12-25).

One version where John picks front, side or back view and gets
cut -> clean -> redraw -> auto-rig with hair physics.

View rules enforced on the split result before rigging:
- back: zero face features (iris/eyewhite/eyelash/eyebrow/nose/
  mouth/blush/glasses dropped; blank face plate under back hair
  may stay, it carries no features).
- side: one eye stack (the larger side wins; the other side's
  iris/eyewhite/eyelash/eyebrow/ear dropped), profile plate.
- front: full face expected; missing eye pair is a named warning,
  nothing dropped.

Dropped layers are removed from manifest.json (files kept on disk
for audit) and recorded in manifest["view"] + view_report.json.
Auto-rig then writes rig.json/PIN_MAP.txt (bones, IK, guided pins,
hair physics + wind presets) via rig.write_rig.
"""
import json
import os

VIEWS = ("front", "side", "back")
FACE_FEATURES = {"iris", "eyewhite", "eyelash", "eyebrow", "nose",
                 "mouth", "blush", "glasses"}
EYE_STACK = {"iris", "eyewhite", "eyelash", "eyebrow", "ear"}


def _base_side(name):
    low = str(name).lower().strip()
    for v in VIEWS:
        if low.startswith(v + " "):
            low = low[len(v) + 1:]
            break
    side = ""
    if low.endswith("-l") or low.endswith("-r"):
        side = low[-1]
        low = low[:-2]
    return low, side


def _area(rec):
    bb = rec.get("bbox") or [0, 0, 0, 0]
    try:
        return max(0, bb[2] - bb[0]) * max(0, bb[3] - bb[1])
    except Exception:
        return 0


def enforce_view(layers, view):
    """Pure: returns (kept, dropped_names, warnings)."""
    if view not in VIEWS:
        raise ValueError(f"view must be one of {VIEWS}, got {view!r}")
    warnings = []
    drop = set()
    if view == "back":
        for rec in layers:
            base, _ = _base_side(rec.get("name", ""))
            if base in FACE_FEATURES:
                drop.add(rec["name"])
    elif view == "side":
        totals = {"l": 0, "r": 0}
        for rec in layers:
            base, side = _base_side(rec.get("name", ""))
            if base in EYE_STACK and side in totals:
                totals[side] += _area(rec) or 1
        if totals["l"] and totals["r"]:
            keep_side = "l" if totals["l"] >= totals["r"] else "r"
            for rec in layers:
                base, side = _base_side(rec.get("name", ""))
                if base in EYE_STACK and side and side != keep_side:
                    drop.add(rec["name"])
            warnings.append(
                f"side view: kept {keep_side} eye stack, dropped "
                f"the other profile-impossible stack")
        elif not (totals["l"] or totals["r"]):
            warnings.append("side view: no eye stack found")
    else:  # front
        sides = {_base_side(r.get("name", ""))[1] for r in layers
                 if _base_side(r.get("name", ""))[0] in
                 ("iris", "eyewhite")}
        if not {"l", "r"} <= sides:
            warnings.append(
                "front view: eye pair incomplete "
                f"(sides present: {sorted(s for s in sides if s)})")
    kept = [r for r in layers if r["name"] not in drop]
    return kept, sorted(drop), warnings


def apply_view(result_dir, view, auto_rig=True):
    """Enforce view rules on a split result + auto-rig it."""
    mpath = os.path.join(result_dir, "manifest.json")
    with open(mpath) as f:
        manifest = json.load(f)
    kept, dropped, warnings = enforce_view(manifest["layers"], view)
    manifest["layers"] = kept
    manifest["view"] = {"view": view, "dropped": dropped,
                        "warnings": warnings}
    manifest.setdefault("warnings", []).extend(warnings)
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=1)
    report = {"view": view, "layers": len(kept), "dropped": dropped,
              "warnings": warnings, "rig": None}
    if auto_rig:
        from .rig import write_rig
        rig = write_rig(result_dir)
        report["rig"] = {
            "bones": len(rig["bones"]),
            "chains": [c["name"] for c in rig["chains"]],
            "physics_parts": sum(1 for p in rig["parts"]
                                 if p.get("physics")),
            "wind_presets": sorted(rig.get("wind_presets", {})),
            "unassigned": rig.get("unassigned", []),
        }
    with open(os.path.join(result_dir, "view_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    return report
