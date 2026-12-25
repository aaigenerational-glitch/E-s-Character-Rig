"""Determinism / reproducibility fingerprint (audit C9).

Scores have been compared across re-splits for hundreds of cycles
with no proof the two runs were the same measurement: a changed
source, a flipped setting, a dirty tree or a re-encoded PNG can all
move a number that then gets credited to a code fix.  The corpus
tool (A13) indexes stored outputs and the diff tool (A14) compares
two folders layer by layer, but neither answers the C9 question:
*is this result provably the same measurement as that one, and if
not, exactly which input or layer differs?*

``fingerprint_result`` hashes, on a read-only pass (the result
folder is never modified):

- identity: tool/schema version, git HEAD + dirty flag, canvas,
  the canonical settings record, and the source record
  (``source_file`` basename + sha256 when the manifest carries it;
  legacy manifests with only an absolute ``source`` path are named
  as a reproducibility gap, never silently trusted);
- every manifest layer twice over: the PNG *file* bytes and the
  decoded RGBA *pixels* (shape included), so a re-encoded but
  pixel-identical layer reads as encoding-only, not as a change;
- claimed px (alpha > 12, the QA line) and transparent-RGB px
  (alpha <= 12 with nonzero RGB, the B11 measure) per layer, so
  the fingerprint also records whether A8's alpha cleanup had run;
- an overall fingerprint: sha256 of the canonical JSON of all of
  the above (the result-dir path is excluded -- moving a folder
  must not change its identity).

``compare_results`` then gives one of three verdicts --
``byte-identical``, ``pixel-identical`` (only PNG encoding or
manifest bookkeeping differs), or ``different`` -- with the
identity fields and layers that differ named one by one.  When
source or settings differ, the report says the score delta is not
attributable to code alone.

Unusable plates are named, not hashed clean (cycle 5191,
mirroring ae-check/QA/crop-sheet/diff cycles 5184-5190): an
alpha-less or wrong-size plate is a named problem with the layer
marked unusable, wrong-shape manifest records (git/source_file/
layers/environment sections) are named instead of crashing or
silently reading as a zero-layer result, and no identical verdict
certifies a measurement when either side's plates are missing,
corrupt or unusable -- the comparison report prints both sides'
problems.

Reproducibility gaps are reported, not hidden: no source hash, a
dirty git tree, settings absent.  Model file hashes and library
versions were standing gaps when this tool landed (cycle 5131);
since cycle 5132 ``_manifest_header`` records them in the
manifest's ``environment`` record (see ``environment.py``), so
those gaps now fire only on legacy manifests that predate it --
and, on modern manifests, per model that was missing/not-cached
or per library whose version could not be read.  The environment
record joins the identity (and the fingerprint core) only when
present, so legacy fingerprints stay byte-stable against the
cycle-5131 baselines.  The pipeline uses no RNG, so there is no
seed to record -- verified by grep over the package, cycle 5131,
and now stated in the environment record itself.

Layer matching in ``compare_results`` resolves through the
taxonomy (cycle 5256, mirroring diff's cycle-5244 rename
pairing): a section that changed spelling between runs
(pre-A11 ``Hair strand 01`` -> ``hair strand 01``, ``skirt``
-> ``bottomwear``, bare ``iris-l`` -> ``iris-l (full
circle)``) is one renamed section, compared pixel by pixel
under its new name -- not a dropped layer plus an added one
whose pixel movement is never compared, and a rename with
identical pixels is the same measurement, not ``different``.
Composite order likewise compares by section identity, so a
variant-spelled entry is bookkeeping while a genuine reorder
is named as the difference it is.  The fingerprint hashes
themselves are unchanged: they record what was written,
spelling included, and stay comparable with stored baselines;
only the comparison's verdict reads through spelling drift.
Ambiguous identities (both spellings shipped on one side),
lookalikes, view mismatches and ``_inpainted`` twins never
pair -- they stay added/dropped, named.

Unknown/combined sections are named, never certified (cycle
5280, mirroring strict QA gate 10 / diff 5278 / rig 5279): a
layer whose name resolves to no taxonomy class, or a recorded
multi-constituent combine under a known name, is a named
problem in the fingerprint, its ``combined_from`` joins the
fingerprint core when recorded (absent on ordinary layers, so
stored fingerprints stay stable), it never pairs as a rename,
and no ``pixel-identical`` verdict certifies a measurement
either side holds as a joined piece.  Before this, joining
face+neck into ``face`` at the same pixels verdicts
byte-identical, and kind ``combined`` verdicts
pixel-identical -- improvement by joining, certified as the
same measurement.  A single-constituent combine is a rename
and stays clean.

``python -m amvcharsplit fingerprint <result_dir>
[--compare <other_dir>] [--json] [--out FILE]`` -- ``--out``
writes the fingerprint JSON to FILE (never inside the result
folder unless the caller points it there).
"""
import hashlib
import json
import os

import numpy as np
from PIL import Image

from .taxonomy import parse_layer_name, reference_identity

# Gaps true of a manifest with no environment record (everything
# emitted before cycle 5132 wired one into _manifest_header).
# Named in the fingerprint so a "reproduced" claim carries them;
# a modern manifest replaces them with per-model / per-library
# gaps for whatever could not be recorded.
LEGACY_ENVIRONMENT_GAPS = (
    "model file hashes are not recorded in the manifest "
    "(BiRefNet / U-Net / SAM / LaMa weights could differ "
    "between runs without the manifest noticing)",
    "library versions (numpy / PIL / cv2 / onnxruntime) are "
    "not recorded in the manifest",
    "no RNG seed is recorded; the pipeline currently uses no "
    "random number generation, so this is a gap only if that "
    "changes",
)


def _environment_gaps(environment):
    """Gaps left by a manifest's environment record (or its absence)."""
    if not isinstance(environment, dict) or environment.get("error"):
        return list(LEGACY_ENVIRONMENT_GAPS)
    gaps = []
    # Cycle 5191: a wrong-shape record (models as a list, rng as
    # a string) crashed the fingerprint on .items()/.get(); an
    # unreadable section is an unrecorded one, named as a gap.
    models = environment.get("models")
    if not isinstance(models, dict):
        gaps.append(LEGACY_ENVIRONMENT_GAPS[0])
        models = {}
    for name, rec in sorted(models.items(), key=lambda kv: str(kv[0])):
        if not isinstance(rec, dict) or not rec.get("sha256"):
            status = (rec.get("status", "unrecorded")
                      if isinstance(rec, dict) else "unrecorded")
            gaps.append(
                f"model {name} hash not recorded "
                f"(status: {status}) -- its weights could differ "
                f"between runs without the manifest noticing")
    libraries = environment.get("libraries")
    if not isinstance(libraries, dict):
        gaps.append(LEGACY_ENVIRONMENT_GAPS[1])
        libraries = {}
    for lib, rec in sorted(libraries.items(),
                           key=lambda kv: str(kv[0])):
        if not isinstance(rec, dict) or not rec.get("version"):
            gaps.append(
                f"library {lib} version not recorded "
                f"(distribution not found at split time)")
    rng = environment.get("rng")
    if not (isinstance(rng, dict) and rng.get("note")):
        gaps.append(LEGACY_ENVIRONMENT_GAPS[2])
    return gaps


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      default=str)


def _load_manifest(result_dir, problems):
    path = os.path.join(result_dir, "manifest.json")
    try:
        with open(path) as f:
            manifest = json.load(f)
    except (OSError, ValueError) as e:
        problems.append(f"manifest.json unreadable: {e}")
        return None
    if not isinstance(manifest, dict):
        problems.append("manifest.json is not an object")
        return None
    return manifest


def _name_key(name):
    """Hashable, sortable layer-name key (cycle 5191): a manifest
    layer name that is not a string (hand-edited manifest) crashed
    the duplicate check and the pixel-core sort, or silently
    keyed comparisons on an unhashable value.  Healthy string
    names key as themselves, so stored fingerprints are stable."""
    return name if isinstance(name, str) else repr(name)


def _section_problem(rec):
    """Why a layer record is not its own section, or None.

    Strict QA gate 10's test (cycle 5276), mirrored from the
    stored-output diff (5278) and rig builder (5279): the name
    resolves to no taxonomy class (retrying past a ``view N``
    sheet label, as gate 10 does), or the record is a combine
    of several constituents / kind ``combined`` without a
    single constituent.  A single-constituent combine is a
    rename, not a join, and stays clean.  A non-string/empty
    name is already named as a bad name by the fingerprint, so
    only the joined reason is added for it."""
    name = rec.get("name")
    usable_name = isinstance(name, str) and bool(name)
    parsed = parse_layer_name(name) if usable_name \
        else {"base": None}
    if parsed["base"] is None and usable_name:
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
    if usable_name and parsed["base"] is None:
        why.append("unknown section (combined/lookalike name, "
                   "pixels unaccounted)")
    if joined:
        src = (f" of {constituents}"
               if isinstance(constituents, list) and constituents
               else "")
        why.append(f"combined layer{src} -- a joined piece, "
                   f"not its own section")
    return "; ".join(why) or None


def _canvas_size(manifest):
    """(width, height) when the manifest canvas is usable, else
    None -- same integer-size rule as ae-check (cycle 5184)."""
    canvas = manifest.get("canvas")
    if isinstance(canvas, dict) and all(
            isinstance(canvas.get(k), (int, float))
            and not isinstance(canvas.get(k), bool)
            and float(canvas[k]).is_integer() and canvas[k] > 0
            for k in ("width", "height")):
        return int(canvas["width"]), int(canvas["height"])
    return None


def _layer_fingerprint(result_dir, rec, problems, canvas_size=None):
    name = rec.get("name")
    rel = rec.get("file")
    entry = {"name": name, "file": rel, "parent": rec.get("parent"),
             "kind": rec.get("kind"), "z": rec.get("z"),
             "combined_from": rec.get("combined_from"),
             "section_problem": _section_problem(rec)}
    if entry["section_problem"]:
        # Cycle 5280: record-level, like the diff -- a joined or
        # unknown section is named even when its plate is also
        # unusable, so no identical verdict reads it clean.
        problems.append(
            f"layer {name!r}: {entry['section_problem']}")
    if not isinstance(name, str) or not name:
        problems.append(
            f"layer name {name!r} is not a usable string; the "
            f"layer cannot be matched across results by name")
        entry["bad_name"] = True
    if not isinstance(rel, str) or not rel:
        # Cycle 5191: an int/list file crashed os.path.join.
        problems.append(f"layer {name!r} has no usable file "
                        f"path in the manifest (got {rel!r})")
        entry["missing"] = True
        return entry
    path = os.path.join(result_dir, rel)
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError as e:
        problems.append(f"layer {name!r} file unreadable: {e}")
        entry["missing"] = True
        return entry
    entry["file_sha256"] = _sha256_bytes(raw)
    entry["file_bytes"] = len(raw)
    try:
        with Image.open(path) as im:
            size, mode = im.size, im.mode
            has_alpha = mode in ("RGBA", "LA", "PA") or \
                "transparency" in im.info
            arr = np.asarray(im.convert("RGBA"))
    except Exception as e:  # undecodable PNG: named, not guessed
        problems.append(f"layer {name!r} PNG undecodable: {e}")
        entry["undecodable"] = True
        return entry
    # Cycle 5191: ae-check/QA/crop-sheet/diff all name an
    # alpha-less or wrong-size plate (cycles 5184-5190), but the
    # fingerprint hashed it clean -- a flattened RGB face read
    # as a full-canvas opaque piece (claimed_px inflated to the
    # whole canvas) and a 10x10 thumbnail hair on a 100x100
    # canvas fingerprinted with zero problems, its claimed_px
    # in thumbnail coordinates.  Hashes are still recorded (the
    # folder's identity is what it is); the root cause is named
    # and the layer is marked unusable so compare_results
    # cannot certify it as the same measurement.
    if not has_alpha:
        problems.append(
            f"layer {name!r} file {rel!r} has no alpha channel "
            f"(mode {mode}); its claimed_px is the whole plate, "
            f"not a cut-out section -- re-split, or restore the "
            f"original result folder")
        entry["no_alpha"] = True
    if canvas_size is not None and size != canvas_size:
        problems.append(
            f"layer {name!r} file {rel!r} is {size[0]}x{size[1]}, "
            f"not the {canvas_size[0]}x{canvas_size[1]} canvas; "
            f"its claimed_px is not in canvas coordinates -- "
            f"re-split, or restore the original result folder")
        entry["wrong_size"] = True
    entry["shape"] = list(arr.shape)
    entry["pixel_sha256"] = _sha256_bytes(
        _canonical(entry["shape"]).encode() + arr.tobytes())
    alpha = arr[:, :, 3]
    entry["claimed_px"] = int((alpha > 12).sum())
    entry["transparent_rgb_px"] = int(
        ((alpha <= 12) & (arr[:, :, :3].max(axis=2) > 0)).sum())
    return entry


def fingerprint_result(result_dir):
    """Read-only reproducibility fingerprint of one result folder."""
    problems = []
    manifest = _load_manifest(result_dir, problems)
    report = {"result_dir": result_dir, "problems": problems,
              "gaps": list(LEGACY_ENVIRONMENT_GAPS)}
    if manifest is None:
        report["fingerprint"] = None
        return report

    # Cycle 5191: git/source_file as a string crashed on .get();
    # a wrong-shape record is an unrecorded one, named.
    git = manifest.get("git")
    if git is not None and not isinstance(git, dict):
        problems.append(
            f"manifest git record is not an object (got "
            f"{type(git).__name__}); HEAD/dirty unrecorded")
        git = {}
    git = git or {}
    source_file = manifest.get("source_file")
    if source_file is not None and not isinstance(source_file, dict):
        problems.append(
            f"manifest source_file record is not an object (got "
            f"{type(source_file).__name__}); source hash "
            f"unrecorded")
        source_file = {}
    source_file = source_file or {}
    settings = manifest.get("settings")
    environment = manifest.get("environment")
    gaps = _environment_gaps(environment)
    report["gaps"] = gaps
    identity = {
        "tool": manifest.get("tool"),
        "schema_version": manifest.get("schema_version",
                                       manifest.get("version")),
        "tool_version": manifest.get("tool_version"),
        "git_head": git.get("head"),
        "git_dirty": git.get("dirty"),
        "canvas": manifest.get("canvas"),
        "settings": settings,
        "settings_sha256": (_sha256_bytes(_canonical(settings).encode())
                            if settings is not None else None),
        "source_file": source_file.get("file"),
        "source_sha256": source_file.get("sha256"),
        "source_bytes": source_file.get("bytes"),
        "qa_verdict": manifest.get("qa_verdict"),
        "qa_fail_flags": (len(manifest["qa_fail_flags"])
                          if isinstance(manifest.get("qa_fail_flags"),
                                        list) else None),
    }
    # Environment joins the identity only when the manifest
    # carries one (cycle 5132+): adding a null key would change
    # every legacy fingerprint and break comparison against the
    # cycle-5131 baselines for no information gain.
    if isinstance(environment, dict) and not environment.get("error"):
        identity["environment"] = environment
        identity["environment_sha256"] = _sha256_bytes(
            _canonical(environment).encode())
    if not identity["source_sha256"]:
        gaps.append(
            "source image hash not recorded (legacy manifest: only "
            "an absolute source path) -- the input cannot be "
            "verified byte-for-byte after the folder moves")
    if identity["git_dirty"]:
        gaps.append(
            "split ran from a dirty git tree -- HEAD alone does "
            "not identify the code that produced this result")
    if settings is None:
        gaps.append("settings not recorded in the manifest")
    if identity["tool_version"] is None:
        gaps.append("tool_version not recorded (legacy manifest)")

    # Cycle 5191: layers as a string silently fingerprinted as
    # a zero-layer result with no problems -- an empty character
    # certified as a measurement.  Name the wrong shape; the
    # identity is still recorded.
    raw_layers = manifest.get("layers")
    if raw_layers is not None and not isinstance(raw_layers, list):
        problems.append(
            f"manifest layers is not a list (got "
            f"{type(raw_layers).__name__}); no layers "
            f"fingerprinted -- this is not a split result "
            f"manifest")
        raw_layers = []
    raw_layers = raw_layers or []
    non_objects = sum(1 for rec in raw_layers
                      if not isinstance(rec, dict))
    if non_objects:
        problems.append(
            f"manifest layers holds {non_objects} non-object "
            f"entr{'y' if non_objects == 1 else 'ies'}; skipped, "
            f"not fingerprinted")
    canvas_size = _canvas_size(manifest)
    if canvas_size is None:
        problems.append(
            "manifest has no usable canvas width/height; layer "
            "sizes cannot be checked against the canvas")
    layers = [_layer_fingerprint(result_dir, rec, problems,
                                 canvas_size)
              for rec in raw_layers if isinstance(rec, dict)]
    names = [_name_key(entry["name"]) for entry in layers]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        problems.append(f"duplicate layer names: {', '.join(dupes)}")

    report["identity"] = identity
    # Raw composite order, for compare_results' identity-aware
    # order check (cycle 5256).  Additive report field only:
    # the fingerprint core already hashed the manifest value.
    report["composite_order"] = manifest.get("composite_order")
    report["layers"] = layers
    report["layer_count"] = len(layers)
    report["claimed_px"] = sum(e.get("claimed_px", 0) for e in layers)
    report["transparent_rgb_px"] = sum(
        e.get("transparent_rgb_px", 0) for e in layers)
    # The fingerprint covers identity + per-layer file/pixel hashes
    # in manifest order; result_dir and gaps/problems are excluded
    # (they describe where/how we looked, not what the result is).
    def _core_layer(e):
        core_e = {k: e.get(k) for k in
                  ("name", "file", "parent", "kind", "z",
                   "file_sha256", "pixel_sha256", "shape",
                   "claimed_px")}
        # Cycle 5280: a recorded combine is part of what the
        # result is -- joining two sections under one name at
        # the same pixels must move the fingerprint.  The key
        # joins only when recorded, so fingerprints of ordinary
        # results (no combined_from anywhere) stay byte-stable
        # against stored baselines, like the environment
        # record above.
        if e.get("combined_from") is not None:
            core_e["combined_from"] = e["combined_from"]
        return core_e

    core = {"identity": identity,
            "layers": [_core_layer(e) for e in layers],
            "composite_order": manifest.get("composite_order")}
    report["fingerprint"] = _sha256_bytes(_canonical(core).encode())
    # Pixel identity ignores PNG encoding and file naming: same
    # layer names with the same decoded pixels, same composite
    # order.  This is the "same measurement" line for scores.
    pixel_core = {
        "layers": sorted(
            (_name_key(e["name"]), e.get("pixel_sha256"))
            for e in layers),
        "composite_order": manifest.get("composite_order")}
    report["pixel_fingerprint"] = _sha256_bytes(
        _canonical(pixel_core).encode())
    return report


def compare_results(old_dir, new_dir):
    """Verdict + named differences between two result folders."""
    old = fingerprint_result(old_dir)
    new = fingerprint_result(new_dir)
    result = {"old_dir": old_dir, "new_dir": new_dir,
              "old": old, "new": new,
              "identity_diffs": {}, "added_layers": [],
              "dropped_layers": [], "renamed_layers": [],
              "changed_layers": [],
              "encoding_only_layers": [],
              "composite_order_diff": None, "notes": []}
    if old["fingerprint"] is None or new["fingerprint"] is None:
        result["verdict"] = "uncomparable"
        result["notes"].append(
            "one side has no readable manifest; see problems")
        return result

    for key in ("tool_version", "schema_version", "git_head",
                "git_dirty", "canvas", "settings_sha256",
                "source_file", "source_sha256", "qa_verdict",
                "qa_fail_flags", "environment_sha256"):
        ov, nv = old["identity"].get(key), new["identity"].get(key)
        if ov != nv:
            result["identity_diffs"][key] = {"old": ov, "new": nv}
    if "source_sha256" in result["identity_diffs"] or \
            "settings_sha256" in result["identity_diffs"]:
        result["notes"].append(
            "source or settings differ: any score delta between "
            "these results is NOT attributable to code alone")
    if "environment_sha256" in result["identity_diffs"]:
        # Name which models/libraries moved, not just the hash:
        # a weights swap or a library upgrade is exactly the
        # confound the environment record exists to expose.  A
        # legacy side (no record) diffs against everything.
        def _env_parts(rep):
            env = rep["identity"].get("environment") or {}
            parts = {}
            models = env.get("models")
            for name, rec in (models.items()
                              if isinstance(models, dict) else []):
                parts[f"model {name}"] = (
                    rec.get("sha256") if isinstance(rec, dict)
                    else None)
            libraries = env.get("libraries")
            for lib, rec in (libraries.items()
                             if isinstance(libraries, dict) else []):
                parts[f"library {lib}"] = (
                    rec.get("version") if isinstance(rec, dict)
                    else None)
            parts["python"] = env.get("python")
            return parts
        old_parts, new_parts = _env_parts(old), _env_parts(new)
        moved = [k for k in sorted(set(old_parts) | set(new_parts))
                 if old_parts.get(k) != new_parts.get(k)]
        result["notes"].append(
            "environment differs ("
            + (", ".join(moved) if moved else "record present on "
               "one side only")
            + "): any score delta between these results is NOT "
              "attributable to code alone")

    old_layers = {_name_key(e["name"]): e for e in old["layers"]}
    new_layers = {_name_key(e["name"]): e for e in new["layers"]}
    added = set(new_layers) - set(old_layers)
    dropped = set(old_layers) - set(new_layers)
    # Cycle 5256: exact-spelling matching read a section that
    # changed spelling between runs (Hair strand 01 -> hair
    # strand 01, skirt -> bottomwear) as dropped + added, so a
    # rename with identical pixels verdicts "different" and a
    # rename WITH a pixel change hides the movement entirely.
    # Pair dropped/added sharing a taxonomy identity, 1-to-1
    # only (diff cycle 5244): ambiguous identities, lookalikes
    # (no identity), view mismatches and _inpainted twins stay
    # added/dropped, named, never guessed.
    def _by_identity(names, layers_by_name):
        groups = {}
        for name in names:
            # Cycle 5280: a joined/unknown section never pairs
            # as a rename of one constituent (diff 5278 mirror)
            # -- it stays added/dropped, named below.
            if layers_by_name[name].get("section_problem"):
                continue
            ident = reference_identity(name)
            if ident is not None:
                groups.setdefault(ident, []).append(name)
        return groups

    dropped_by_id = _by_identity(dropped, old_layers)
    added_by_id = _by_identity(added, new_layers)
    pairs = [(name, name)
             for name in sorted(set(old_layers) & set(new_layers))]
    for ident in sorted(set(dropped_by_id) & set(added_by_id),
                        key=repr):
        olds, news = dropped_by_id[ident], added_by_id[ident]
        if len(olds) == 1 and len(news) == 1:
            pairs.append((olds[0], news[0]))
            dropped.discard(olds[0])
            added.discard(news[0])
            result["renamed_layers"].append(
                {"old": olds[0], "new": news[0]})
    result["renamed_layers"].sort(key=lambda r: r["new"])
    result["added_layers"] = sorted(added)
    result["dropped_layers"] = sorted(dropped)
    for old_name, name in sorted(pairs, key=lambda p: p[1]):
        o, n = old_layers[old_name], new_layers[name]
        if o.get("pixel_sha256") != n.get("pixel_sha256"):
            change = {
                "name": name,
                "old_claimed_px": o.get("claimed_px"),
                "new_claimed_px": n.get("claimed_px"),
                "old_shape": o.get("shape"),
                "new_shape": n.get("shape")}
            if old_name != name:
                change["old_name"] = old_name
            result["changed_layers"].append(change)
        elif o.get("file_sha256") != n.get("file_sha256"):
            result["encoding_only_layers"].append(name)
    if result["renamed_layers"]:
        result["notes"].append(
            "renamed layers (same section, spelling changed): "
            + ", ".join(f"{r['old']} -> {r['new']}"
                        for r in result["renamed_layers"]))

    # Composite order compares by section identity too: a
    # variant-spelled entry ("Face"/"skirt" for face/bottomwear)
    # is bookkeeping, while a genuine reorder -- previously a
    # bare "different" verdict with no named cause anywhere in
    # the report -- is named.  Unknown entries key by exact
    # spelling, so a lookalike swap still diffs.
    def _order_keys(order):
        if not isinstance(order, list):
            return None
        keys = []
        for entry in order:
            ident = reference_identity(entry)
            keys.append(("identity", ident) if ident is not None
                        else ("exact", repr(entry)))
        return keys

    old_order, new_order = old.get("composite_order"), \
        new.get("composite_order")
    old_keys, new_keys = _order_keys(old_order), \
        _order_keys(new_order)
    if old_keys is not None and new_keys is not None:
        order_same = old_keys == new_keys
    else:
        order_same = old_order == new_order
    if not order_same:
        result["composite_order_diff"] = {"old": old_order,
                                          "new": new_order}
        result["notes"].append(
            "composite order differs: "
            f"{old_order!r} -> {new_order!r}")

    # Cycle 5191: a layer missing/corrupt/unusable on BOTH sides
    # has pixel_sha256 None on both sides, so two folders whose
    # face plate is corrupt text and whose hair plate is absent
    # compared "byte-identical" (same corrupt bytes) or, with
    # different corrupt bytes, "pixel-identical -- scores are
    # the same measurement", and the comparison report printed
    # neither side's problems.  Identical bytes are still
    # identical bytes, but no verdict may certify a measurement
    # neither folder actually contains: pixel-identical is
    # refused, and every identical verdict carries the problems.
    def _unusable(rep):
        return sorted(
            _name_key(e["name"]) for e in rep["layers"]
            if e.get("missing") or e.get("undecodable")
            or e.get("no_alpha") or e.get("wrong_size")
            or e.get("bad_name"))
    unusable = {"old": _unusable(old), "new": _unusable(new)}
    result["unusable_layers"] = unusable
    # Cycle 5280: unknown/combined sections per side, deduped.
    # Identical joined folders are still byte-identical files
    # (problems named, note below), but pixel-identical --
    # "scores are the same measurement" -- is refused whenever
    # either side holds a joined/unknown section, exactly as
    # for unusable plates: a score over a joined piece is not
    # a measurement of its own section.
    def _section_problems(rep):
        found = {}
        for e in rep["layers"]:
            if e.get("section_problem"):
                found.setdefault(
                    f"{_name_key(e['name'])}: "
                    f"{e['section_problem']}", None)
        return sorted(found)
    section_problems = {"old": _section_problems(old),
                        "new": _section_problems(new)}
    result["section_problems"] = section_problems
    if section_problems["old"] or section_problems["new"]:
        result["notes"].append(
            "unknown/combined sections (not their own section) "
            "-- old: "
            + ("; ".join(section_problems["old"]) or "none")
            + "; new: "
            + ("; ".join(section_problems["new"]) or "none")
            + "; see problems")
    if unusable["old"] or unusable["new"]:
        result["notes"].append(
            "unusable layer plates (missing/corrupt/alpha-less/"
            "wrong-size) -- old: "
            + (", ".join(unusable["old"]) or "none")
            + "; new: " + (", ".join(unusable["new"]) or "none")
            + "; see problems -- neither score is a measurement "
              "of those layers")

    if old["fingerprint"] == new["fingerprint"]:
        result["verdict"] = "byte-identical"
        if old["problems"] or new["problems"]:
            result["notes"].append(
                "the folders are byte-identical, problems "
                "included; that certifies the same files, not a "
                "usable measurement")
    elif not result["added_layers"] \
            and not result["dropped_layers"] \
            and not result["changed_layers"] \
            and result["composite_order_diff"] is None \
            and len(old_layers) == len(old["layers"]) \
            and len(new_layers) == len(new["layers"]) \
            and not unusable["old"] and not unusable["new"] \
            and not section_problems["old"] \
            and not section_problems["new"]:
        # Every section paired (exact or renamed), pixels equal
        # per pair, composite order equal by identity.  The
        # layer-count guards keep duplicate names -- collapsed
        # by the name dicts above, and already named as a
        # problem -- from certifying a measurement one side
        # holds twice.  (Pixel-fingerprint equality alone was
        # the pre-5256 test; it hashes raw spellings, so a pure
        # rename could never reach this verdict.)
        result["verdict"] = "pixel-identical"
        result["notes"].append(
            "same layers, same decoded pixels, same composite "
            "order; only PNG encoding or manifest bookkeeping "
            "(spelling included) differs -- scores are the "
            "same measurement")
    else:
        result["verdict"] = "different"
    return result


def format_report(report):
    lines = []
    if "verdict" in report:  # a comparison
        lines.append(f"verdict: {report['verdict']}")
        lines.append(f"  old: {report['old_dir']} "
                     f"fingerprint {report['old']['fingerprint']}")
        lines.append(f"  new: {report['new_dir']} "
                     f"fingerprint {report['new']['fingerprint']}")
        for key, diff in sorted(report["identity_diffs"].items()):
            lines.append(f"  identity {key}: {diff['old']!r} -> "
                         f"{diff['new']!r}")
        if report["added_layers"]:
            lines.append("  added layers: "
                         + ", ".join(report["added_layers"]))
        if report["dropped_layers"]:
            lines.append("  dropped layers: "
                         + ", ".join(report["dropped_layers"]))
        for rename in report.get("renamed_layers") or []:
            lines.append(f"  renamed layer: {rename['old']} -> "
                         f"{rename['new']}")
        if report.get("composite_order_diff"):
            diff = report["composite_order_diff"]
            lines.append("  composite order: "
                         f"{diff['old']!r} -> {diff['new']!r}")
        for change in report["changed_layers"]:
            lines.append(
                f"  changed layer {change['name']}: claimed "
                f"{change['old_claimed_px']} -> "
                f"{change['new_claimed_px']} px")
        if report["encoding_only_layers"]:
            lines.append("  encoding-only layers (pixels equal): "
                         + ", ".join(report["encoding_only_layers"]))
        for side in ("old", "new"):
            for problem in (report.get("section_problems")
                            or {}).get(side) or []:
                lines.append(f"  {side} section problem: "
                             f"{problem}")
        for note in report["notes"]:
            lines.append(f"  note: {note}")
        # Cycle 5191: the comparison report printed neither
        # side's problems, so a corrupt/missing plate on both
        # sides read as a clean identical verdict.
        for side in ("old", "new"):
            for problem in report[side]["problems"]:
                lines.append(f"  {side} problem: {problem}")
        return "\n".join(lines)

    ident = report.get("identity") or {}
    lines.append(f"result: {report['result_dir']}")
    lines.append(f"fingerprint: {report['fingerprint']}")
    lines.append(f"pixel fingerprint: "
                 f"{report.get('pixel_fingerprint')}")
    lines.append(
        f"layers: {report.get('layer_count')}  claimed px: "
        f"{report.get('claimed_px')}  transparent-RGB px: "
        f"{report.get('transparent_rgb_px')}")
    lines.append(
        f"tool {ident.get('tool_version')} schema "
        f"{ident.get('schema_version')} git {ident.get('git_head')}"
        f"{' (dirty)' if ident.get('git_dirty') else ''} "
        f"source {ident.get('source_file')} "
        f"sha256 {ident.get('source_sha256')}")
    lines.append(f"QA: {ident.get('qa_verdict')} "
                 f"({ident.get('qa_fail_flags')} fail flags)")
    for problem in report["problems"]:
        lines.append(f"problem: {problem}")
    for gap in report["gaps"]:
        lines.append(f"gap: {gap}")
    return "\n".join(lines)
