"""Regression corpus curation (audit A13).

Stored split outputs have accumulated for hundreds of cycles with no
index: the same source re-split at many HEADs, sim/probe/preserved
copies beside the baselines, and no way to tell which folder a light
fix should replay against.  Scores have been compared across outputs
that were not the same measurement.

``scan_corpus`` indexes every ``manifest.json`` under a root,
deduplicates by (source hash, git HEAD, settings) and labels each
output golden / preserved / sim / probe / stale / current.
``golden_set`` resolves the small named set every light fix replays
against; a member with no stored output is reported missing, never
silently substituted with a lookalike.  ``python -m amvcharsplit
corpus <root>`` prints the index without running a split.

Unknown/combined sections (strict QA gate 10, cycle 5276) are
named per entry as ``section_problems``, separate from the
shape/readability ``problems``: the manifest read fine, but a
joined piece is not its own section, so the index must not file
it as an ordinary output, call a clean output its exact
duplicate, or present a joined golden baseline without saying so
(loop cycle 5283, mirror of the diff 5278 / determinism 5280).
"""
import hashlib
import json
import os

from .taxonomy import parse_layer_name

# The golden replay set: name -> (preferred result-dir basenames,
# source basename).  Preferred dirs are the recorded baselines;
# the source basename is only a cross-check, not a substitute --
# a different output of the same source is a different measurement.
GOLDEN = {
    "schoolgirl": (("out_school_fix",), "schoolgirl.jpg"),
    "full-body": (("out_full_fix",), "fullbody.jpg"),
    "sheet": (("out_sheet_fix",), "sheet3.jpg"),
    "turnaround": (("out_turnaround",), "turnaround_modl.png"),
    "scene": (("out_scene",), "scene_chair.jpg"),
    "demo": (("out_demo", "demo_result"), "demo_character.png"),
    # Hand-built cleaned neck/hands example (John's clean/redraw
    # target).  No manifest for it was found in the stored outputs
    # when this was written; it stays in the set so its absence is
    # reported every scan instead of being forgotten.
    "cleaned-neck-hands": (("cleaned_neck_hands", "out_cleaned_neck_hands"),
                           None),
}

_GOLDEN_DIRS = {d for dirs, _ in GOLDEN.values() for d in dirs}


def _sha256_file(path, cache):
    if path not in cache:
        try:
            h = hashlib.sha256()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(65536), b""):
                    h.update(chunk)
            cache[path] = h.hexdigest()
        except OSError:
            cache[path] = None
    return cache[path]


def _section(entry, m, key):
    """A manifest section that must be a JSON object when present.

    Wrong shape is a named problem and the section reads as absent:
    the index must never crash on, or silently trust, a field whose
    shape it cannot interpret (mirror of the stored-output
    consumers hardened in cycles 5180-5193)."""
    value = m.get(key)
    if value is None and key not in m:
        return {}
    if not isinstance(value, dict):
        entry["problems"].append(f"manifest {key} is not a JSON object")
        return {}
    return value


def _section_problem(rec):
    """Why a layer record is not its own section, or None.

    Strict QA gate 10's test (cycle 5276), mirrored from the
    stored-output diff (5278) and determinism fingerprint
    (5280): the name resolves to no taxonomy class (retrying
    past a ``view N`` sheet label, as gate 10 does), or the
    record is a combine of several constituents / kind
    ``combined`` without a single constituent.  A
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


def _text(entry, value, what):
    if value is None or isinstance(value, str):
        return value
    entry["problems"].append(f"{what} is not a string")
    return None


def _entry(manifest_path, root, sha_cache):
    result_dir = os.path.dirname(manifest_path)
    entry = {
        "dir": os.path.relpath(result_dir, root),
        "name": os.path.basename(result_dir),
        "manifest": os.path.relpath(manifest_path, root),
        "problems": [],
        "section_problems": [],
    }
    try:
        with open(manifest_path) as f:
            m = json.load(f)
    except (OSError, ValueError) as e:
        entry["problems"].append(f"unreadable manifest: {e}")
        return entry
    if not isinstance(m, dict):
        entry["problems"].append("manifest is not a JSON object")
        return entry
    source = _text(entry, m.get("source"), "manifest source") or ""
    source_file = _section(entry, m, "source_file")
    recorded_file = _text(entry, source_file.get("file"),
                          "manifest source_file.file")
    entry["source"] = os.path.basename(source) or recorded_file
    recorded_sha = source_file.get("sha256")
    if recorded_sha is not None and not (
            isinstance(recorded_sha, str) and len(recorded_sha) == 64
            and all(c in "0123456789abcdefABCDEF"
                    for c in recorded_sha)):
        # A bogus digest would poison dedupe identity: two outputs
        # sharing it would group as the same source.
        entry["problems"].append(
            "manifest source_file.sha256 is not a SHA-256 hex digest")
        recorded_sha = None
    entry["source_sha256"] = recorded_sha or (
        _sha256_file(source, sha_cache) if source else None)
    git = _section(entry, m, "git")
    entry["git_head"] = _text(entry, git.get("head"),
                              "manifest git.head")
    dirty = git.get("dirty")
    if dirty is not None and not isinstance(dirty, bool):
        entry["problems"].append("manifest git.dirty is not a boolean")
        dirty = None
    entry["git_dirty"] = dirty
    for key in ("tool_version", "schema_version"):
        value = m.get(key, m.get("version")) if key == "schema_version" \
            else m.get(key)
        if value is not None and (isinstance(value, bool)
                                  or not isinstance(value, (str, int))):
            entry["problems"].append(f"manifest {key} is not a "
                                     "string or integer")
            value = None
        entry[key] = value
    entry["settings"] = _section(entry, m, "settings")
    layers = m.get("layers")
    if not isinstance(layers, list):
        entry["problems"].append("manifest has no layers list")
        layers = []
        entry["layers"] = None
    else:
        if any(not isinstance(r, dict) for r in layers):
            entry["problems"].append(
                "manifest layers contains non-object entries")
        layers = [r for r in layers if isinstance(r, dict)]
        entry["layers"] = len(layers)
    # Unknown/combined sections, named record-level (the index
    # does not open plates, so there is no usable-plate test to
    # hide behind), deduped per (name, reason) like the diff.
    seen_sections = set()
    for r in layers:
        why = _section_problem(r)
        if why and (repr(r.get("name")), why) not in seen_sections:
            seen_sections.add((repr(r.get("name")), why))
            entry["section_problems"].append(
                f"layer {r.get('name')!r}: {why}")
    # Output signature: same source+HEAD+settings re-run after an
    # uncommitted edit is a different measurement, not a duplicate.
    # Only outputs whose layer names/pixels also match are dupes.
    # A recorded combine is part of what the output is (cycle
    # 5283, mirror of determinism 5280): joining face+neck under
    # "face" at the same names/pixels, or kind "combined" alone,
    # must not signature-match the clean output and call it the
    # redundant duplicate.  The combine record joins only when
    # recorded, so ordinary signatures stay byte-stable.
    def _sig_layer(r):
        sig_r = [r.get("name"), r.get("pixels")]
        if r.get("combined_from") is not None:
            sig_r.append(r.get("combined_from"))
        if r.get("kind") == "combined":
            sig_r.append("kind:combined")
        return sig_r
    sig = json.dumps([_sig_layer(r) for r in layers],
                     default=str)
    entry["output_signature"] = hashlib.sha256(
        sig.encode()).hexdigest()[:16]
    entry["qa_verdict"] = _text(entry, m.get("qa_verdict"),
                                "manifest qa_verdict")
    fails = m.get("qa_fail_flags")
    if fails is not None and not isinstance(fails, list):
        entry["problems"].append(
            "manifest qa_fail_flags is not a list")
        fails = None
    entry["qa_fail_flags"] = len(fails) if isinstance(fails, list) else None
    if entry["qa_verdict"] is None:
        qa_path = os.path.join(result_dir, "qa.json")
        try:
            with open(qa_path) as f:
                qa = json.load(f)
        except FileNotFoundError:
            qa = None
        except (OSError, ValueError) as e:
            entry["problems"].append(f"unreadable qa.json: {e}")
            qa = None
        if qa is not None:
            if not isinstance(qa, dict):
                entry["problems"].append(
                    "qa.json is not a JSON object")
            else:
                entry["qa_verdict"] = _text(entry, qa.get("verdict"),
                                            "qa.json verdict")
                qf = qa.get("fail_flags")
                if qf is not None and not isinstance(qf, list):
                    entry["problems"].append(
                        "qa.json fail_flags is not a list")
                    qf = None
                entry["qa_fail_flags"] = (len(qf)
                                          if isinstance(qf, list)
                                          else None)
    return entry


def _labels(entry, current_head):
    name = entry["name"].lower()
    labels = []
    if entry["name"] in _GOLDEN_DIRS:
        labels.append("golden")
    if "_sim" in name or name.startswith("sim"):
        labels.append("sim")
    if "probe" in name:
        labels.append("probe")
    if any(t in name for t in ("_pre", "_prev", "_old", "preserved",
                               "_before", "backup")):
        labels.append("preserved")
    # Stale = produced by code that is not the current HEAD (or by
    # code too old to record one).  Golden baselines are stale by
    # this measure and that is fine -- they are the recorded
    # measurement, not a claim about current code.
    if current_head is not None and entry.get("git_head") != current_head:
        labels.append("stale")
    elif current_head is not None:
        labels.append("current")
    return labels


def _input_key(entry):
    return (entry.get("source_sha256") or entry.get("source"),
            entry.get("git_head"),
            json.dumps(entry.get("settings") or {}, sort_keys=True,
                       default=str))


def _dedupe_key(entry):
    return _input_key(entry) + (entry.get("output_signature"),)


def scan_corpus(root, current_head=None):
    """Index every manifest under ``root``.

    Returns {"root", "entries", "duplicate_groups", "golden",
    "counts"}.  Entries are sorted by dir; duplicate groups list
    outputs sharing (source hash, HEAD, settings) with the
    canonical member first (golden dir preferred, then shortest
    path -- deterministic, never mtime, so the index is stable
    across copies of the tree).
    """
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        # A missing/file root is not an empty corpus: reporting
        # "0 manifests, golden all missing" for a typo'd path reads
        # as a measurement (mirror of hard-negatives, cycle 5193).
        raise ValueError(f"corpus root is not a directory: {root!r}")
    sha_cache = {}
    entries = []

    def _walk_error(error):
        raise error

    for dirpath, dirnames, filenames in os.walk(root,
                                                onerror=_walk_error):
        dirnames.sort()
        if "manifest.json" in filenames:
            entries.append(_entry(os.path.join(dirpath, "manifest.json"),
                                  root, sha_cache))
    entries.sort(key=lambda e: e["dir"])
    for e in entries:
        e["labels"] = _labels(e, current_head) if not e["problems"] else []
    # Dedupe/same-input claims need a source identity: outputs
    # with no recorded source (empty manifests, proof fixtures)
    # share the all-unknown key without being the same measurement.
    identified = [e for e in entries if not e["problems"]
                  and (e.get("source_sha256") or e.get("source"))]
    groups = {}
    for e in identified:
        groups.setdefault(_dedupe_key(e), []).append(e)
    duplicate_groups = []
    for key, members in sorted(groups.items(),
                               key=lambda kv: kv[1][0]["dir"]):
        if len(members) < 2:
            continue
        members = sorted(
            members,
            key=lambda e: (e["name"] not in _GOLDEN_DIRS,
                           len(e["dir"]), e["dir"]))
        duplicate_groups.append({
            "source": members[0].get("source"),
            "source_sha256": key[0] if key[0] and len(str(key[0])) == 64
                             else None,
            "git_head": key[1],
            "settings": members[0].get("settings"),
            "canonical": members[0]["dir"],
            "duplicates": [e["dir"] for e in members[1:]],
        })
    input_groups = {}
    for e in identified:
        input_groups.setdefault(_input_key(e), []).append(e)
    same_input = [v for v in input_groups.values() if len(v) > 1]
    counts = {}
    for e in entries:
        if e["problems"]:
            counts["unreadable"] = counts.get("unreadable", 0) + 1
        elif e["labels"]:
            for label in e["labels"]:
                counts[label] = counts.get(label, 0) + 1
        else:
            # Readable but no label applies (no --head given, plain
            # name): that is not "unreadable".
            counts["unlabeled"] = counts.get("unlabeled", 0) + 1
    return {"root": root, "entries": entries,
            "duplicate_groups": duplicate_groups,
            "golden": golden_set(entries), "counts": counts,
            "same_input_groups": len(same_input),
            "same_input_outputs": sum(len(v) for v in same_input)}


def golden_set(entries):
    """Resolve the golden replay set against scanned entries.

    Each member is {"status": "present", "dir", ...},
    {"status": "missing", "looked_for": [...]} or
    {"status": "unreadable", "dir", "problems"} -- a same-source
    output under a different name does not fill the slot, and a
    golden folder whose manifest cannot be read is not a usable
    baseline just because the folder exists.
    """
    by_name = {}
    for e in entries:
        by_name.setdefault(e["name"], e)
    out = {}
    for member, (dirs, source) in GOLDEN.items():
        found = next((by_name[d] for d in dirs if d in by_name), None)
        if found is None:
            out[member] = {"status": "missing", "looked_for": list(dirs),
                           "source": source}
        elif found.get("problems"):
            out[member] = {"status": "unreadable", "dir": found["dir"],
                           "problems": list(found["problems"]),
                           "section_problems": list(
                               found.get("section_problems") or []),
                           "source": source}
        else:
            out[member] = {
                "status": "present", "dir": found["dir"],
                "source": found.get("source"),
                "source_matches": (source is None
                                   or found.get("source") == source),
                "git_head": found.get("git_head"),
                "layers": found.get("layers"),
                "qa_verdict": found.get("qa_verdict"),
                "qa_fail_flags": found.get("qa_fail_flags"),
                # A joined/unknown piece in the baseline is named
                # beside "present", never filed as an ordinary
                # replay target (cycle 5283).
                "section_problems": list(
                    found.get("section_problems") or []),
            }
    return out


def format_report(scan):
    lines = [f"corpus: {len(scan['entries'])} manifests under "
             f"{scan['root']}"]
    if scan["counts"]:
        lines.append("labels: " + ", ".join(
            f"{k}={v}" for k, v in sorted(scan["counts"].items())))
    dupes = sum(len(g["duplicates"]) for g in scan["duplicate_groups"])
    lines.append(f"exact-duplicate groups: "
                 f"{len(scan['duplicate_groups'])} ({dupes} redundant "
                 f"outputs); same source+HEAD+settings groups: "
                 f"{scan.get('same_input_groups', 0)} covering "
                 f"{scan.get('same_input_outputs', 0)} outputs "
                 f"(different layer output = different measurement)")
    for g in scan["duplicate_groups"]:
        lines.append(f"  {g['source']} @ {g['git_head']}: canonical "
                     f"{g['canonical']}, duplicates "
                     f"{', '.join(g['duplicates'])}")
    lines.append("golden replay set:")
    for member, info in scan["golden"].items():
        if info["status"] == "missing":
            lines.append(f"  {member}: MISSING (looked for "
                         f"{', '.join(info['looked_for'])})")
        elif info["status"] == "unreadable":
            warn = ""
            if info.get("section_problems"):
                warn = ("  [section problems: "
                        + "; ".join(info["section_problems"]) + "]")
            lines.append(f"  {member}: UNREADABLE {info['dir']} "
                         f"({'; '.join(info['problems'])}){warn}")
        else:
            warn = "" if info["source_matches"] else \
                f"  [source mismatch: {info['source']}]"
            if info.get("section_problems"):
                warn += ("  [section problems: "
                         + "; ".join(info["section_problems"]) + "]")
            lines.append(f"  {member}: {info['dir']} "
                         f"({info['layers']} layers, HEAD "
                         f"{info['git_head']}, QA {info['qa_verdict']} "
                         f"{info['qa_fail_flags']} fail flags){warn}")
    unreadable = [e for e in scan["entries"] if e["problems"]]
    for e in unreadable:
        lines.append(f"  unreadable: {e['manifest']}: "
                     f"{'; '.join(e['problems'])}")
    sectioned = [e for e in scan["entries"]
                 if e.get("section_problems")]
    if sectioned:
        lines.append(f"entries with unknown/combined sections: "
                     f"{len(sectioned)}")
        for e in sectioned:
            lines.append(f"  section problems: {e['dir']}: "
                         f"{'; '.join(e['section_problems'])}")
    return "\n".join(lines)
