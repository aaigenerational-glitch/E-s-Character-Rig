/*
 * AMVCharSplit - ExtendScript host for After Effects (MVP).
 *
 * Runs the local Python backend:
 *   python -m amvcharsplit split INPUT -o OUT [flags]
 *   python -m amvcharsplit combine DIR --parts a,b --name merged
 *   python -m amvcharsplit restore DIR
 * then imports the PNG layers from manifest.json into a comp, with each
 * layer's anchor point AND position set to its pivot (so the full-canvas
 * layers stay aligned while each part rotates around its own centre),
 * and parents applied from the manifest.
 *
 * NOTE: AE is single-threaded, so system.callSystem BLOCKS the AE UI for
 * the length of the run (about 1-2 minutes on CPU). That is the same
 * trade-off the AMVCharSplit passes panel makes; it is called out in the panel.
 */

function csSplitArgs(s) { return String(s).split("|"); }

function csQuoteCmd(cmd) {
    return '"' + cmd + '"';
}

function csIsWin() { return $.os.indexOf("Windows") !== -1; }

function csTrim(s) {
    return String(s === null || s === undefined ? "" : s)
        .replace(/^\s+|\s+$/g, "");
}

function csHomeDir() {
    var h = "";
    try { h = $.getenv(csIsWin() ? "USERPROFILE" : "HOME") || ""; }
    catch (eEnv) { h = ""; }
    if (!h) {
        try { h = new Folder("~").fsName; } catch (eHome) { h = "~"; }
    }
    return String(h).replace(/\\/g, "/").replace(/\/+$/, "");
}

/* Expand a leading ~ and resolve ./ ../ segments textually, so a
   candidate built from $.fileName (host/../../backend) compares and
   displays as the real folder. Backslashes become slashes; ExtendScript
   File/Folder and cmd /d both accept them on Windows. */
function csNormPath(p) {
    p = csTrim(p).replace(/\\/g, "/");
    if (p === "~") { p = csHomeDir(); }
    else if (p.indexOf("~/") === 0) { p = csHomeDir() + p.slice(1); }
    var prefix = "";
    var rest = p;
    var m = p.match(/^([A-Za-z]:)(\/.*)?$/);
    if (m) { prefix = m[1]; rest = m[2] || "/"; }
    else if (p.charAt(0) === "/") { prefix = ""; rest = p; }
    var parts = rest.split("/"), out = [], i, seg;
    for (i = 0; i < parts.length; i++) {
        seg = parts[i];
        if (!seg || seg === ".") { continue; }
        if (seg === "..") {
            if (out.length && out[out.length - 1] !== "..") { out.pop(); }
            else if (!prefix && p.charAt(0) !== "/") { out.push(".."); }
        } else { out.push(seg); }
    }
    var joined = out.join("/");
    if (prefix) { return prefix + "/" + joined; }
    if (p.charAt(0) === "/") { return "/" + joined; }
    return joined || ".";
}

function csBackendValid(dir) {
    if (!dir) { return false; }
    try {
        return new File(csNormPath(dir) +
                        "/amvcharsplit/__main__.py").exists;
    } catch (e) { return false; }
}

function csHostDir() {
    try {
        var f = new File($.fileName);
        if (f && f.parent) { return csNormPath(f.parent.fsName); }
    } catch (e) { /* fall through to the CEP-folder candidates */ }
    return "";
}

function csPushUnique(list, value) {
    if (!value) { return; }
    for (var i = 0; i < list.length; i++) {
        if (list[i] === value) { return; }
    }
    list.push(value);
}

/* Every folder that might hold the Python backend, best first: what
   the panel fields say, the backend/ folder the installer bundles
   inside this extension, the dev-checkout root above AE/cep-extension,
   the old hand-cloned homes, and the per-user CEP install folder.
   A candidate counts only if amvcharsplit/__main__.py is inside it. */
function csToolDirCandidates(given) {
    var list = [], home = csHomeDir(), host = csHostDir();
    given = csTrim(given);
    if (given) {
        csPushUnique(list, csNormPath(given));
        csPushUnique(list, csNormPath(given + "/backend"));
        if (/\/amvcharsplit$/.test(csNormPath(given))) {
            csPushUnique(list, csNormPath(given + "/.."));
        }
    }
    if (host) {
        csPushUnique(list, csNormPath(host + "/../backend"));
        csPushUnique(list, csNormPath(host + "/../../backend"));
        csPushUnique(list, csNormPath(host + "/../../../"));
    }
    csPushUnique(list, csNormPath(home + "/AMVCharSplit"));
    csPushUnique(list, csNormPath(home + "/E-s-Character-Rig"));
    if (csIsWin()) {
        var appData = "";
        try { appData = $.getenv("APPDATA") || ""; } catch (e) {}
        if (!appData) { appData = home + "/AppData/Roaming"; }
        csPushUnique(list, csNormPath(appData +
            "/Adobe/CEP/extensions/com.amvcharsplit.panel/backend"));
    } else {
        csPushUnique(list, csNormPath(home +
            "/Library/Application Support/Adobe/CEP/extensions/" +
            "com.amvcharsplit.panel/backend"));
    }
    return list;
}

/* Python commands to try, best first. On Windows the old panel
   default "python3" is usually the Microsoft Store stub (or nothing),
   so it is tried last, after the py launcher and real install paths. */
function csPythonCandidates(given) {
    var list = [], i, v;
    given = csTrim(given);
    if (csIsWin()) {
        if (given && given.toLowerCase() !== "python3") {
            csPushUnique(list, given);
        }
        csPushUnique(list, "py -3");
        csPushUnique(list, "py");
        csPushUnique(list, "python");
        var bases = [], envNames = ["LOCALAPPDATA", "ProgramFiles",
                                    "ProgramFiles(x86)"];
        for (i = 0; i < envNames.length; i++) {
            var val = "";
            try { val = $.getenv(envNames[i]) || ""; } catch (e) {}
            if (val) { bases.push(String(val).replace(/\\/g, "/")); }
        }
        var versions = ["314", "313", "312", "311", "310", "39"];
        for (i = 0; i < bases.length; i++) {
            for (v = 0; v < versions.length; v++) {
                var cand = bases[i] + (i === 0 ? "/Programs/Python/Python"
                                               : "/Python") +
                           versions[v] + "/python.exe";
                if (new File(cand).exists) { csPushUnique(list, cand); }
            }
        }
        for (v = 0; v < versions.length; v++) {
            var rootCand = "C:/Python" + versions[v] + "/python.exe";
            if (new File(rootCand).exists) {
                csPushUnique(list, rootCand);
            }
        }
        csPushUnique(list, "python3");
    } else {
        if (given) { csPushUnique(list, given); }
        csPushUnique(list, "python3");
        var macPaths = ["/opt/homebrew/bin/python3",
                        "/usr/local/bin/python3", "/usr/bin/python3"];
        for (i = 0; i < macPaths.length; i++) {
            if (new File(macPaths[i]).exists) {
                csPushUnique(list, macPaths[i]);
            }
        }
        csPushUnique(list, "python");
    }
    return list;
}

/* Quote a Python command for the shell. "py -3" is a launcher plus
   an argument, not a path with a space; a real path with spaces
   (C:/Program Files/Python312/python.exe) is quoted whole. */
function csPyCmd(py) {
    py = csTrim(py);
    var sp = py.indexOf(" ");
    if (sp !== -1 && !new File(py).exists) {
        var exe = py.slice(0, sp), rest = csTrim(py.slice(sp + 1));
        if (exe.indexOf("/") === -1 && exe.indexOf("\\") === -1 &&
                rest.charAt(0) === "-") {
            return '"' + exe + '" ' + rest;
        }
    }
    return '"' + py + '"';
}

function csShell(toolDir, py, moduleArgs) {
    toolDir = csNormPath(toolDir);
    if (csIsWin()) {
        return 'cmd /c "cd /d "' + toolDir + '" && ' + csPyCmd(py) +
               ' ' + moduleArgs + '"';
    }
    return 'cd "' + toolDir + '" && ' + csPyCmd(py) + ' ' + moduleArgs;
}

/* Probe one Python candidate inside the backend folder: it must run,
   be 3.9+, import the amvcharsplit package from that folder, and
   import the core deps (numpy, PIL, cv2) the splitter needs. */
function csProbePython(py, toolDir) {
    var probe = {py: py, runs: false, version: "", versionOk: false,
                 importOk: false, depsOk: false, detail: ""};
    if ((py.indexOf("/") !== -1 || py.indexOf("\\") !== -1) &&
            py.indexOf(" ") === -1 && !new File(py).exists) {
        probe.detail = "file not found";
        return probe;
    }
    var out = "";
    try {
        out = String(system.callSystem(csShell(toolDir, py,
            "-c \"import sys;print('CS_PY_OK %d.%d'" +
            "%(sys.version_info[0],sys.version_info[1]));" +
            "import amvcharsplit;print('CS_IMPORT_OK')\"")));
    } catch (e) { out = String(e); }
    var m = out.match(/CS_PY_OK (\d+)\.(\d+)/);
    if (!m) {
        probe.detail = csTrim(out).slice(-200) || "did not run";
        return probe;
    }
    probe.runs = true;
    probe.version = m[1] + "." + m[2];
    probe.versionOk = (parseInt(m[1], 10) > 3) ||
        (parseInt(m[1], 10) === 3 && parseInt(m[2], 10) >= 9);
    probe.importOk = out.indexOf("CS_IMPORT_OK") !== -1;
    if (!probe.importOk) {
        probe.detail = csTrim(out).slice(-200);
        return probe;
    }
    var depOut = "";
    try {
        depOut = String(system.callSystem(csShell(toolDir, py,
            "-c \"import numpy,PIL,cv2;print('CS_DEPS_OK')\"")));
    } catch (e2) { depOut = String(e2); }
    probe.depsOk = depOut.indexOf("CS_DEPS_OK") !== -1;
    if (!probe.depsOk) { probe.detail = csTrim(depOut).slice(-300); }
    return probe;
}

var csResolvedCache = {key: "", result: null};

/* Resolve (toolDir, python) to a backend + interpreter that actually
   work, auto-finding both when the panel fields are blank, stale or
   the old broken defaults. Returns {ok, toolDir, python, detail} or
   {ok:false, error} naming exactly what was tried and how to fix it. */
function csResolveBackend(toolDir, py) {
    var key = csTrim(toolDir) + "|" + csTrim(py);
    if (csResolvedCache.key === key && csResolvedCache.result) {
        return csResolvedCache.result;
    }
    var result = csResolveBackendUncached(toolDir, py);
    csResolvedCache = {key: key, result: result};
    return result;
}

function csResolveBackendUncached(toolDir, py) {
    var fixHint = "click 'Fix paths' in Advanced (QA / Export tab), " +
        "or reinstall with the installer (it bundles the Python " +
        "backend into the panel folder), then restart After Effects.";
    var dirs = csToolDirCandidates(toolDir), foundDir = "", i;
    for (i = 0; i < dirs.length; i++) {
        if (csBackendValid(dirs[i])) { foundDir = dirs[i]; break; }
    }
    if (!foundDir) {
        return {ok: false, error:
            "Python backend not found: no amvcharsplit/__main__.py in " +
            "any of these folders: " + dirs.join(" ; ") +
            ". To fix: " + fixHint};
    }
    var pys = csPythonCandidates(py), tried = [], best = null;
    for (i = 0; i < pys.length; i++) {
        var probe = csProbePython(pys[i], foundDir);
        tried.push(pys[i] + (probe.runs
            ? " (Python " + probe.version +
              (probe.depsOk ? ", deps ok" : ", deps missing") + ")"
            : " (did not run)"));
        if (probe.runs && probe.versionOk && probe.importOk &&
                probe.depsOk) {
            return {ok: true, toolDir: foundDir, python: pys[i],
                    detail: "Python " + probe.version +
                            ", backend + deps OK"};
        }
        if (probe.runs && (!best || (probe.versionOk &&
                probe.importOk && !(best.versionOk && best.importOk)))) {
            best = probe;
        }
    }
    var req = foundDir + "/requirements.txt";
    if (!best) {
        return {ok: false, error:
            "No working Python found (backend folder is " + foundDir +
            "). Tried: " + tried.join(" ; ") + ". Install Python " +
            "3.9 or newer from python.org (tick 'Add python.exe to " +
            "PATH' / the py launcher on Windows), then run: " +
            "python -m pip install -r \"" + req + "\" and " + fixHint};
    }
    if (!best.versionOk) {
        return {ok: false, error:
            "Python is too old: " + best.py + " is Python " +
            best.version + ", E's Char Rig needs 3.9 or newer " +
            "(backend folder is " + foundDir + "). Tried: " +
            tried.join(" ; ") + ". Install a newer Python, then run: " +
            "python -m pip install -r \"" + req + "\" and " + fixHint};
    }
    if (!best.importOk) {
        return {ok: false, error:
            "Python " + best.version + " (" + best.py + ") runs but " +
            "cannot import the backend in " + foundDir + ": " +
            best.detail + ". " + fixHint};
    }
    return {ok: false, error:
        "Python " + best.version + " (" + best.py + ") and the " +
        "backend (" + foundDir + ") were found, but the Python " +
        "packages are missing (numpy / Pillow / opencv): " +
        best.detail + ". Install them with: " + csPyCmd(best.py) +
        " -m pip install -r \"" + req + "\", then " + fixHint};
}

/* args: toolDir|python. Clears the cache and re-resolves from
   scratch; the client fills the fields + settings.json from OK. */
function csFixPaths(argsStr) {
    var a = csSplitArgs(argsStr || "");
    csResolvedCache = {key: "", result: null};
    var r = csResolveBackend(a[0] || "", a[1] || "");
    if (!r.ok) { return "ERROR:" + r.error; }
    return "OK:" + r.toolDir + "|" + r.python + "|" + r.detail;
}

function csRunBackend(toolDir, py, moduleArgs, what) {
    var r = csResolveBackend(toolDir, py);
    if (!r.ok) { return {error: r.error}; }
    var res = String(system.callSystem(
        csShell(r.toolDir, r.python, moduleArgs)));
    return {res: res, toolDir: r.toolDir, python: r.python,
            failHint: what + " did not finish (backend " + r.toolDir +
                ", Python " + r.python + "). If this mentions a " +
                "missing module, install the packages with: " +
                csPyCmd(r.python) + " -m pip install -r \"" +
                r.toolDir +
                "/requirements.txt\", then click 'Fix paths' in " +
                "Advanced. Last output: " + csTrim(res).slice(-800)};
}

function csOutFolder(srcPath) {
    var f = new File(srcPath);
    var parent = f.parent ? f.parent.fsName : "";
    var base = f.name.replace(/\.[^\.]+$/, "");
    return parent + "/" + base + "_Parts";
}

/* The layer the user selected on the timeline: footage -> its file;
   composition -> rendered to a temp movie first (same rules as the
   AMVCharSplit passes panel); anything else is a plain error. */
function csSelectedSource() {
    var comp = app.project.activeItem;
    if (!(comp && comp instanceof CompItem)) {
        return "ERROR:Open a composition and select the character layer first.";
    }
    var sel = comp.selectedLayers;
    if (!sel || sel.length < 1) {
        return "ERROR:Select the character layer on the timeline first.";
    }
    var layer = sel[0];
    var src = layer.source;
    if (src instanceof FootageItem) {
        if (src.file) { return "OK:" + src.file.fsName; }
        return "ERROR:The selected layer has no file on disk (generated footage?).";
    }
    if (src instanceof CompItem) {
        var outPath = Folder.temp.fsName + "/amvcharsplit_src.mov";
        app.beginUndoGroup("AMVCharSplit: render selected comp");
        var rq = app.project.renderQueue.items.add(src);
        var om = rq.outputModule(1);
        om.file = new File(outPath);
        app.project.renderQueue.render();
        app.endUndoGroup();
        var f = new File(outPath);
        if (f.exists) { return "OK:" + outPath; }
        return "ERROR:The render of the selected composition did not produce a file.";
    }
    return "ERROR:The selected layer is not footage or a composition.";
}

/* args: toolDir|python|src|removeBg|cutHair|completeHidden|upscale|underlap|lineSens|colorize|cleanAll|keepWeapon|view */
function csGenerate(argsStr) {
    var a = csSplitArgs(argsStr);
    var dir = a[0], py = a[1], src = a[2];
    if (!src) { return "ERROR:No source image given."; }
    var out = csOutFolder(src);
    var margs = "-m amvcharsplit split " + csQuoteCmd(src) +
                " -o " + csQuoteCmd(out);
    if (a[3] !== "1") { margs += " --no-remove-bg"; }
    if (a[4] !== "1") { margs += " --no-cut-hair"; }
    if (a[5] !== "1") { margs += " --no-complete-hidden"; }
    if (a[6] && a[6] !== "1") { margs += " --upscale " + a[6]; }
    if (a[7]) { margs += " --underlap " + a[7]; }
    if (a[8]) { margs += " --line-sensitivity " + a[8]; }
    if (a[9] === "1") { margs += " --colorize"; }
    if (a[10] === "1") { margs += " --clean-all"; }
    margs += (a[11] === "0") ? " --remove-weapon" : " --keep-weapon";
    if (a[12] === "front" || a[12] === "side" || a[12] === "back") {
        margs += " --view " + a[12];
    }
    var run = csRunBackend(dir, py, margs, "The splitter");
    if (run.error) { return "ERROR:" + run.error; }
    var res = run.res;
    /* Loop cycle 5167: a manifest.json in the out folder proves
       nothing -- re-generating a source whose _Parts folder
       already holds a previous split leaves that stale manifest
       in place when this split fails, and the panel then built
       a comp from the old character while reporting success.
       The backend prints "split": true only after a completed
       split; require it (same pattern as csRestore). */
    if (res.indexOf('"split": true') === -1) {
        return "ERROR:" + run.failHint;
    }
    var man = new File(out + "/manifest.json");
    if (!man.exists) {
        return "ERROR:The splitter ran (backend " + run.toolDir +
               ", Python " + run.python + ") but produced no " +
               "manifest.json in " + out + ". Last output: " +
               csTrim(res).slice(-800);
    }
    return "OK:" + out;
}

/* args: toolDir|python|src|detector|keypoints|samEnc|samDec
   Runs find-characters; candidates land in <src>_Characters with
   characters.json + numbered transparent cutouts/thumbnails. */
function csFindCharacters(argsStr) {
    var a = csSplitArgs(argsStr);
    var dir = a[0], py = a[1], src = a[2];
    if (!src) { return "ERROR:No source image given."; }
    var f = new File(src);
    var parent = f.parent ? f.parent.fsName : "";
    var base = f.name.replace(/\.[^\.]+$/, "");
    var out = parent + "/" + base + "_Characters";
    var margs = "-m amvcharsplit find-characters " +
                csQuoteCmd(src) + " -o " + csQuoteCmd(out);
    if (a[3]) { margs += " --pose-detector " + csQuoteCmd(a[3]); }
    if (a[4]) { margs += " --pose-keypoints " + csQuoteCmd(a[4]); }
    if (a[5]) { margs += " --sam-encoder " + csQuoteCmd(a[5]); }
    if (a[6]) { margs += " --sam-decoder " + csQuoteCmd(a[6]); }
    var run = csRunBackend(dir, py, margs, "The character finder");
    if (run.error) { return "ERROR:" + run.error; }
    var doc = new File(out + "/characters.json");
    if (!doc.exists) {
        return "ERROR:" + run.failHint;
    }
    return "OK:" + out;
}

function csReadCharacters(dir) {
    var mf = new File(dir + "/characters.json");
    if (!mf.exists) { return "ERROR:No characters.json in " + dir; }
    mf.open("r");
    var txt = mf.read();
    mf.close();
    return txt;
}

function csReadManifest(dir) {
    var mf = new File(dir + "/manifest.json");
    if (!mf.exists) { return "ERROR:No manifest.json in " + dir; }
    mf.open("r");
    var txt = mf.read();
    mf.close();
    return txt;
}

/* AE label per taxonomy family (mirrors aeplan.FAMILY_LABELS);
   red (1) is reserved for problem layers. */
var CS_FAMILY_LABELS = {hair: 10, skin: 6, feature: 13, topwear: 8,
    bottomwear: 14, leg: 15, hosiery: 3, footwear: 12, accessory: 2, scene: 9};

/* Loop cycle 5181: a corrupt or wrong-shape manifest.json used
   to throw raw out of csBuildComp (eval of corrupt JSON, canvas
   of a list manifest, name of a null layer) -- the CEP client
   showed a bare "EvalScript error." with no fix named, even
   though ae-check reports the same folder cleanly (cycle 5180).
   Validate the shapes the import actually dereferences, before
   the undo group / any import, and refuse naming the check. */
function csManifestProblem(man) {
    if (!man || typeof man !== "object" || man instanceof Array) {
        return "manifest.json is not a JSON object";
    }
    if (!(man.layers instanceof Array)) {
        return "manifest.json layers is not a list of layer objects";
    }
    for (var i = 0; i < man.layers.length; i++) {
        var rec = man.layers[i];
        if (!rec || typeof rec !== "object" || rec instanceof Array) {
            return "manifest.json layer " + (i + 1) +
                " is not a layer object";
        }
        /* Loop cycle 5184: a layer with no usable name/file
           passed this validator, then threw mid-build (lay
           name / File path built from undefined) after earlier
           layers imported; ae-check names both. */
        if (typeof rec.name !== "string" || !rec.name ||
                typeof rec.file !== "string" || !rec.file) {
            return "manifest.json layer " + (i + 1) +
                " has no usable name/file";
        }
    }
    if (!man.canvas || typeof man.canvas.width !== "number" ||
            typeof man.canvas.height !== "number" ||
            !(man.canvas.width > 0) || !(man.canvas.height > 0) ||
            man.canvas.width % 1 !== 0 ||
            man.canvas.height % 1 !== 0) {
        return "manifest.json has no usable canvas width/height";
    }
    return null;
}

// Loop cycle 5250: parent/composite references resolve
// through the taxonomy identity (view+base+side+piece+
// inpainted; full-circle is completeness, not identity),
// mirroring aeplan._resolve_reference -- "Face", "skirt",
// "ears-l" and bare "iris-l" name the shipped face /
// bottomwear / ear-l / "iris-l (full circle)" sections,
// not layers that were never emitted. Exact spelling
// wins; several identity matches are ambiguous, never
// guessed; lookalikes ("faceplate") never resolve.
var csREF_BASES = {"hair strand": true, "front hair": true, "back hair": true, "hair base": true, "face": true, "neck": true, "ear": true, "iris": true, "eyewhite": true, "eyelash": true, "eyebrow": true, "nose": true, "mouth": true, "blush": true, "arm": true, "hands": true, "leg": true, "sleeve": true, "topwear": true, "collar": true, "bodice": true, "bottomwear": true, "belt": true, "footwear": true, "glasses": true, "headwear": true, "prop": true, "background": true, "handwear": true, "hosiery": true, "accessory": true};
var csREF_ALIASES = {"skirt": "bottomwear",
    "ears": "ear", "legs": "leg"};
function csRefBaseOf(rest) {
    var side = "", piece = "", m = rest.match(
        /^(.*?)(?: piece)? ([0-9]+)$/);
    if (m && m[2].length <= 6 && parseInt(m[2], 10) >= 1 &&
            (csREF_BASES[m[1]] || csREF_ALIASES[m[1]] ||
             csREF_BASES[m[1].split("-").slice(0, -1).join("-")] ||
             csREF_ALIASES[m[1].split("-").slice(0, -1).join("-")])) {
        rest = m[1]; piece = String(parseInt(m[2], 10));
    }
    if (rest.slice(-2) === "-l" || rest.slice(-2) === "-r") {
        side = rest.slice(-1); rest = rest.slice(0, -2);
    }
    var base = csREF_ALIASES[rest] || rest;
    return csREF_BASES[base]
        ? {base: base, side: side, piece: piece} : null;
}
function csRefIdentity(name) {
    if (typeof name !== "string") return null;
    var low = name.toLowerCase().replace(/\s+/g, " ")
        .replace(/^ | $/g, "");
    var inpainted = "";
    if (low.slice(-10) === "_inpainted") {
        inpainted = "1"; low = low.slice(0, -10);
    }
    if (low.slice(-14) === " (full circle)") {
        low = low.slice(0, -14);
    }
    var view = "", rest = low, views = ["front", "back", "side"], vi;
    for (vi = 0; vi < views.length; vi++) {
        if (low.indexOf(views[vi] + " ") === 0) {
            var cand = low.slice(views[vi].length + 1);
            if (csRefBaseOf(cand)) { view = views[vi]; rest = cand; }
            break;
        }
    }
    var parsed = csRefBaseOf(rest);
    if (!parsed) return null;
    return view + "|" + parsed.base + "|" + parsed.side + "|" +
        parsed.piece + "|" + inpainted;
}
function csResolveRef(ref, firstAe) {
    if (firstAe.hasOwnProperty(ref)) {
        return {target: firstAe[ref], ambiguous: false};
    }
    var ident = csRefIdentity(ref), candidates = [], name;
    if (ident === null) return {target: null, ambiguous: false};
    for (name in firstAe) {
        if (firstAe.hasOwnProperty(name) &&
                csRefIdentity(name) === ident) {
            candidates.push(firstAe[name]);
        }
    }
    if (candidates.length === 1) {
        return {target: candidates[0], ambiguous: false};
    }
    return {target: null, ambiguous: candidates.length > 1};
}

/* Loop cycle 5258: label family derives from the layer NAME
   through the taxonomy, mirroring aeplan._family_of. Reading
   only rec.taxonomy.family left every layer without a stored
   record (most stored layers) unlabelled while ae-check
   promised family colours, and obeyed a stale/hand-edited
   record over the name. A recorded family that disagrees is
   named, never obeyed. */
var csFAMILY_OF_BASE = {"hair strand": "hair", "front hair": "hair", "back hair": "hair", "hair base": "hair", "face": "skin", "neck": "skin", "ear": "skin", "iris": "feature", "eyewhite": "feature", "eyelash": "feature", "eyebrow": "feature", "nose": "feature", "mouth": "feature", "blush": "feature", "arm": "skin", "hands": "skin", "leg": "leg", "sleeve": "topwear", "topwear": "topwear", "collar": "topwear", "bodice": "topwear", "bottomwear": "bottomwear", "belt": "footwear", "footwear": "footwear", "glasses": "accessory", "headwear": "accessory", "prop": "scene", "background": "scene", "handwear": "skin", "hosiery": "hosiery", "accessory": "accessory"};
function csFamilyOf(name) {
    var ident = csRefIdentity(name);
    if (!ident && typeof name === "string") {
        // Loop cycle 5297: retry past a "view N" sheet
        // label, mirroring aeplan._section_name -- a
        // numbered extra front pose ("view 2 face") is
        // that section, not an unknown class.
        var m = name.match(/^view ([0-9]+) (.+)$/i);
        if (m) ident = csRefIdentity(m[2]);
    }
    return ident ? csFAMILY_OF_BASE[ident.split("|")[1]] : null;
}

// Loop cycle 5297: mirror of aeplan._unknown_problem --
// an unknown-only section (bare "hair", "faceplate")
// imported here named only "unknown taxonomy class (no
// label colour)" with label 0, while a joined piece
// (5281) and Rig.jsx/CEP/crop/contact all mark it red.
// Named record-level in the first pass (beside a missing
// file too) and red-labelled; scene/alias/known-twin/
// recorded-gap/view-N sections stay clean.
function csUnknownProblem(rec) {
    if (typeof rec.name !== "string") return null;
    if (csRefIdentity(rec.name)) return null;
    var m = rec.name.match(/^view ([0-9]+) (.+)$/i);
    if (m && csRefIdentity(m[2])) return null;
    return "unknown section (combined/lookalike name, " +
        "pixels unaccounted) -- red-labelled, " +
        "not its own section";
}

// Loop cycle 5260: the stored taxonomy record is judged
// whole, mirroring aeplan._taxonomy_problem -- the family-
// only check above it (5258) stayed silent when the class
// disagreed inside one family (face recorded as neck),
// when known/family were recorded in a non-matching type,
// when the record was not an object at all, and for every
// unknown layer (the stored "hair" recorded as skin), so
// AE import named fewer stale records than ae-check.
// Only recorded fields are judged; an alias class spelling
// (skirt/ears/legs) names the same class.
function csTaxonomyProblem(rec) {
    if (!("taxonomy" in rec) || rec.taxonomy === null) {
        return null;
    }
    var tax = rec.taxonomy;
    if (typeof tax !== "object" || tax instanceof Array) {
        return "taxonomy is not an object " +
            "(label colour from the layer name)";
    }
    var ident = csRefIdentity(rec.name);
    if (!ident && typeof rec.name === "string") {
        var vm = rec.name.match(/^view ([0-9]+) (.+)$/i);
        if (vm) ident = csRefIdentity(vm[2]);
    }
    var wantClass = ident ? ident.split("|")[1] : null;
    var wantFamily = wantClass
        ? csFAMILY_OF_BASE[wantClass] : null;
    var shown = function (v) {
        if (typeof v === "string") return "'" + v + "'";
        if (v === null) return "None";
        if (v === true) return "True";
        if (v === false) return "False";
        return String(v);
    };
    var bad = [];
    if ("class" in tax) {
        var recorded = tax["class"];
        if (typeof recorded === "string") {
            var low = recorded.toLowerCase()
                .replace(/^\s+|\s+$/g, "");
            recorded = csREF_ALIASES[low] || low;
        }
        if (recorded !== wantClass) {
            bad.push("class " + shown(tax["class"]) +
                " recorded, name is " + shown(wantClass));
        }
    }
    if ("family" in tax && tax.family !== wantFamily) {
        bad.push("family " + shown(tax.family) +
            " recorded, name is " + shown(wantFamily));
    }
    if ("known" in tax && tax.known !== !!wantClass) {
        bad.push("known " + shown(tax.known) +
            " recorded, name is " + shown(!!wantClass));
    }
    if (!bad.length) return null;
    return "taxonomy record disagrees with layer name (" +
        bad.join("; ") + "; label colour from the name " +
        "-- stale taxonomy or a hand-edited manifest)";
}

// Loop cycle 5281: mirror of aeplan._joined_problem --
// a join recorded under a known name ("front hair"
// combined_from front+back hair, or kind "combined")
// imported as that section with its family label and no
// problem named.  Several distinct constituents, or
// kind "combined" without a single constituent; a
// single-constituent combine is a rename and stays
// clean.  Still imported, named and red-labelled.
function csCombinedProblem(rec) {
    var cons = rec.combined_from;
    var isList = cons instanceof Array;
    var distinct = {};
    var nDistinct = 0;
    var shown = function (v) {
        if (typeof v === "string") return "'" + v + "'";
        if (v === null) return "None";
        if (v === true) return "True";
        if (v === false) return "False";
        return String(v);
    };
    if (isList) {
        for (var ci = 0; ci < cons.length; ci++) {
            var key = shown(cons[ci]);
            if (!distinct[key]) {
                distinct[key] = true;
                nDistinct++;
            }
        }
    }
    var joined = (isList && nDistinct > 1) ||
        (rec.kind === "combined" &&
         !(isList && cons.length === 1));
    if (!joined) return null;
    var src = "";
    if (isList && cons.length) {
        var parts = [];
        for (var pi = 0; pi < cons.length; pi++) {
            parts.push(shown(cons[pi]));
        }
        src = " of [" + parts.join(", ") + "]";
    }
    return "combined layer" + src + " -- a joined piece, " +
        "not its own section";
}

function csBuildComp(dir) {
    var txt = csReadManifest(dir);
    if (txt.indexOf("ERROR:") === 0) { return txt; }
    var man = null;
    try { man = eval("(" + txt + ")"); } catch (eParse) { man = null; }
    var manProblem = man ? csManifestProblem(man)
        : "manifest.json could not be parsed";
    if (manProblem) {
        return "ERROR:" + manProblem + ", so nothing was " +
            "imported. Check the folder with: " +
            "python -m amvcharsplit ae-check <result folder> " +
            "(re-split or Restore if the manifest is damaged).";
    }
    /* Loop cycle 5177: a multi-view sheet root is not one
       character -- importing it stacks every figure on the
       root's downscaled overview canvas (ae-check said "no
       problems" for the stored sheet's 43 layers / 3 figures,
       and open-earlier-result built that comp). Rigging a sheet
       root was refused in cycle 5174; importing one is refused
       here, before anything is imported, naming each view's own
       full-scale folder. Mirrors aeplan._sheet_problem. */
    if (man.views && man.views.length) {
        var sheetLabels = [], sheetFolders = [], vi;
        for (vi = 0; vi < man.views.length; vi++) {
            if (man.views[vi] && man.views[vi].label) {
                sheetLabels.push(man.views[vi].label);
                sheetFolders.push("views/" + man.views[vi].label);
            }
        }
        if (sheetLabels.length) {
            return "ERROR:This is a multi-view sheet result " +
                "(views: " + sheetLabels.join(", ") + "): " +
                "importing this folder stacks every figure on " +
                "the sheet root's downscaled overview canvas, " +
                "not one character. Open a view's own folder " +
                "instead: " + sheetFolders.join(", ") + ".";
        }
    }
    var W = man.canvas.width, H = man.canvas.height;
    var dirFile = new Folder(dir);
    var compName = dirFile.name + "_comp";
    var problems = [];

    app.beginUndoGroup("AMVCharSplit: build comp");
    var folder = app.project.items.addFolder(dirFile.name);
    var items = {};      /* ae_name -> footage item */
    var aeNames = [];    /* parallel to man.layers */
    var firstAe = {};    /* manifest name -> first ae_name */
    var used = {};
    var i, rec, f, io, item;
    for (i = 0; i < man.layers.length; i++) {
        rec = man.layers[i];
        /* duplicate names: disambiguate, never overwrite a part */
        var aeName = rec.name;
        if (used[aeName]) {
            aeName = rec.name + " [" + (rec.id || "dupe") + "]";
            problems.push("duplicate layer name '" + rec.name +
                          "' imported as '" + aeName + "'");
        }
        used[aeName] = true;
        aeNames.push(aeName);
        if (!firstAe[rec.name]) firstAe[rec.name] = aeName;
        var joinProblem0 = csCombinedProblem(rec);
        if (joinProblem0) {
            problems.push("layer '" + rec.name + "': " +
                joinProblem0);
        }
        var unknownProblem0 = csUnknownProblem(rec);
        if (unknownProblem0) {
            problems.push("layer '" + rec.name + "': " +
                unknownProblem0);
        }
        f = new File(dir + "/" + rec.file);
        if (!f.exists) {
            problems.push("missing file for layer '" + rec.name +
                          "': " + rec.file + " (not imported)");
            continue;
        }
        /* exists is not importable (loop cycle 5185): a directory
           sitting where the PNG should be and a zero-length file
           both pass exists, and importFile throws on them -- and
           on any corrupt file -- mid-build, after the undo group
           opened and earlier layers imported, leaving a partial
           import. ae-check names these files; here they are
           skipped with a named problem, like a missing file. */
        if (new Folder(dir + "/" + rec.file).exists ||
                f.length === 0) {
            problems.push("layer '" + rec.name + "': file " +
                          rec.file + " is a directory or empty, " +
                          "not an image (not imported; run " +
                          "ae-check on this folder)");
            continue;
        }
        io = new ImportOptions(f);
        try { item = app.project.importFile(io); }
        catch (eImport) {
            problems.push("layer '" + rec.name + "': AE could " +
                          "not import " + rec.file + " (" +
                          eImport + ") (not imported; run " +
                          "ae-check on this folder)");
            continue;
        }
        item.name = rec.id + "_" + rec.name;
        item.parentFolder = folder;
        items[aeName] = item;
        if (rec.pixels === 0) {
            problems.push("layer '" + rec.name +
                          "': empty layer (0 px) shipped as a section");
        }
    }
    var comp = app.project.items.addComp(compName, W, H, 1, 10, 30);
    comp.parentFolder = folder;

    var added = {};
    var count = 0;
    /* Stack order back-to-front, mirroring aeplan.plan_import:
       composite_order first (a late-carve layer is appended to
       man.layers but inserted into composite_order, so raw
       manifest order is NOT stack order), remaining layers by z
       ascending. Where layers.add() drops a new layer in the
       stack is not relied on -- the old front-to-back loop here
       and the rig importer's back-to-front loop cannot both be
       right under one add() semantics, and one of them stacked
       the character inside-out. Instead every layer is moved to
       the beginning in back-to-front order after adding, so the
       frontmost layer ends on top either way. */
    var stackIdx = [], placed = {}, compOrder =
        man.composite_order || [], k, j;
    for (k = 0; k < compOrder.length; k++) {
        var resolved = csResolveRef(compOrder[k], firstAe);
        if (resolved.ambiguous) {
            problems.push("composite_order names ambiguous " +
                          "layer '" + compOrder[k] +
                          "' (matches multiple layers under " +
                          "different spellings)");
            continue;
        }
        if (!resolved.target) {
            problems.push("composite_order names unknown layer '" +
                          compOrder[k] + "'");
            continue;
        }
        for (j = 0; j < man.layers.length; j++) {
            if (aeNames[j] === resolved.target) {
                if (!placed[j]) {
                    placed[j] = true;
                    stackIdx.push(j);
                }
                break;
            }
        }
    }
    var rest = [];
    for (i = 0; i < man.layers.length; i++) {
        if (!placed[i]) rest.push(i);
    }
    rest.sort(function (a, b) {
        var za = typeof man.layers[a].z === "number" ?
            man.layers[a].z : 0;
        var zb = typeof man.layers[b].z === "number" ?
            man.layers[b].z : 0;
        return za !== zb ? za - zb : a - b;
    });
    stackIdx = stackIdx.concat(rest);
    for (k = 0; k < stackIdx.length; k++) {
        i = stackIdx[k];
        rec = man.layers[i];
        item = items[aeNames[i]];
        if (!item) { continue; }
        var lay = comp.layers.add(item);
        lay.name = aeNames[i];
        var fam = csFamilyOf(rec.name);
        var taxProblem = csTaxonomyProblem(rec);
        if (taxProblem) {
            problems.push("layer '" + rec.name + "': " +
                taxProblem);
        }
        var joinProblem = csCombinedProblem(rec);
        var unknownProblem = csUnknownProblem(rec);
        lay.label = (rec.pixels === 0 || joinProblem ||
            unknownProblem) ? 1
            : (CS_FAMILY_LABELS[fam] || 0);
        if (rec.in_composite === false) lay.enabled = false;
        added[aeNames[i]] = lay;
        count++;
    }
    for (k = 0; k < stackIdx.length; k++) {
        i = stackIdx[k];
        if (added[aeNames[i]]) {
            added[aeNames[i]].moveToBeginning();
        }
    }
    /* parenting first, then anchor/position in parent space (parents are
       identity-mapped: anchor == position, no rotation/scale) */
    for (i = 0; i < man.layers.length; i++) {
        rec = man.layers[i];
        if (!rec.parent || !added[aeNames[i]]) continue;
        var resolvedP = csResolveRef(rec.parent, firstAe);
        var target = resolvedP.target;
        if (resolvedP.ambiguous) {
            problems.push("layer '" + rec.name + "': parent '" +
                          rec.parent + "' matches multiple " +
                          "layers under different spellings " +
                          "(left unparented)");
        } else if (target && target === aeNames[i]) {
            problems.push("layer '" + rec.name +
                          "': parent is itself " +
                          "(left unparented)");
        } else if (target && added[target]) {
            try { added[aeNames[i]].parent = added[target]; }
            catch (e) {
                problems.push("layer '" + rec.name + "': parenting to '" +
                              rec.parent + "' failed (" + e.toString() + ")");
            }
        } else {
            problems.push("layer '" + rec.name + "': parent '" +
                          rec.parent + "' " +
                          (target ? "was not imported (missing file)"
                                  : "is not in the manifest") +
                          " (left unparented)");
        }
    }
    for (i = 0; i < man.layers.length; i++) {
        rec = man.layers[i];
        var l2 = added[aeNames[i]];
        /* a malformed pivot (not [x, y] numbers) is the no-pivot
           problem below, not a mid-build setValue throw after the
           undo group opened (loop cycle 5181) */
        if (l2 && rec.pivot instanceof Array &&
                typeof rec.pivot[0] === "number" &&
                typeof rec.pivot[1] === "number") {
            l2.transform.anchorPoint.setValue([rec.pivot[0], rec.pivot[1], 0]);
            l2.transform.position.setValue([rec.pivot[0], rec.pivot[1], 0]);
        } else if (l2) {
            problems.push("layer '" + rec.name +
                          "': no pivot (anchor left at layer origin)");
        }
    }
    comp.comment = "AMVCharSplit AE import: " + count + " layer(s) " +
        "planned of " + man.layers.length + " in the manifest\n" +
        (problems.length
            ? problems.length + " problem(s):\n  - " + problems.join("\n  - ")
            : "no problems: every layer imports as named");
    app.endUndoGroup();
    return "OK:" + compName + ":" + count +
        (problems.length ? "|" + problems.length + " import problem(s) - " +
                           "see the comp comment" : "");
}
/* args: compName|layerName */
function csSelectLayer(argsStr) {
    var a = csSplitArgs(argsStr);
    for (var i = 1; i <= app.project.numItems; i++) {
        var it = app.project.item(i);
        if (it instanceof CompItem && it.name === a[0]) {
            it.openInViewer();
            for (var j = 1; j <= it.numLayers; j++) {
                it.layer(j).selected = (it.layer(j).name === a[1]);
            }
            return "OK";
        }
    }
    return "ERROR:Comp not found: " + a[0];
}

/* args: resultDir|namesCsv|mergedName|toolDir|python */
function csCombine(argsStr) {
    var a = csSplitArgs(argsStr);
    var margs = "-m amvcharsplit combine " + csQuoteCmd(a[0]) +
                " --parts " + csQuoteCmd(a[1]) +
                " --name " + csQuoteCmd(a[2]);
    var run = csRunBackend(a[3], a[4], margs, "Combine");
    if (run.error) { return "ERROR:" + run.error; }
    var res = run.res;
    /* Loop cycle 5167: combine runs on a folder that already
       has a manifest.json, so checking for one could never
       fail -- a refused combine (unknown part, merged name
       colliding with a surviving layer) reported "combined"
       and the panel rebuilt the comp from the un-combined
       layers. Require the backend's success marker instead. */
    if (res.indexOf('"combined": true') === -1) {
        return "ERROR:" + run.failHint;
    }
    return "OK:combined";
}

/* args: resultDir|toolDir|python
   Loop cycle 5166: restore runs in Python, not as a bare file
   copy -- copying manifest_original.json over manifest.json left
   qa.json, previews/contact sheet and rig.json/PIN_MAP.txt
   describing the pre-restore (combined) layer set.  The backend
   validates the snapshot (refusing, manifest untouched, when a
   snapshot layer file is gone) and refreshes the derived
   artifacts on the restored set. */
function csRestore(argsStr) {
    var a = csSplitArgs(argsStr);
    var orig = new File(a[0] + "/manifest_original.json");
    if (!orig.exists) { return "ERROR:No original manifest to restore from."; }
    var margs = "-m amvcharsplit restore " + csQuoteCmd(a[0]);
    var run = csRunBackend(a[1], a[2], margs, "Restore");
    if (run.error) { return "ERROR:" + run.error; }
    if (run.res.indexOf('"restored": true') === -1) {
        return "ERROR:" + run.failHint;
    }
    return "OK:restored";
}

function csOpenFolder(dir) {
    var cmd;
    if ($.os.indexOf("Windows") !== -1) {
        cmd = 'explorer "' + dir.replace(/\//g, "\\") + '"';
    } else if ($.os.indexOf("Mac") !== -1) {
        cmd = 'open "' + dir + '"';
    } else {
        cmd = 'xdg-open "' + dir + '"';
    }
    system.callSystem(cmd);
    return "OK";
}

/* E's Char Rig panel controls (Hair Physics presets/manual wind,
   Animate master trims): set named effect values on CTRL_MASTER in
   the active comp. argsStr = "Name=value|Name=value". Every name
   must resolve or nothing is silently half-applied: missing layer
   or missing effect returns ERROR naming it (same rule as
   rig.apply_wind_preset). Slider/Angle/Checkbox all expose their
   value as property(1). */
function csSetControls(argsStr) {
    var comp = app.project.activeItem;
    if (!comp || !(comp instanceof CompItem)) {
        return "ERROR:Open the rigged comp first (no active comp).";
    }
    var ctrl = null, i;
    for (i = 1; i <= comp.numLayers; i++) {
        if (comp.layer(i).name === "CTRL_MASTER") {
            ctrl = comp.layer(i); break;
        }
    }
    if (!ctrl) {
        return "ERROR:No CTRL_MASTER layer in the active comp -- " +
            "build the rig first (Rig tab / rig builder).";
    }
    var pairs = csSplitArgs(argsStr), todo = [], j;
    for (j = 0; j < pairs.length; j++) {
        var eq = pairs[j].lastIndexOf("=");
        if (eq < 1) { return "ERROR:Bad control pair: " + pairs[j]; }
        var name = pairs[j].substring(0, eq);
        var value = parseFloat(pairs[j].substring(eq + 1));
        if (isNaN(value)) {
            return "ERROR:Bad value for " + name + ": " + pairs[j];
        }
        var fx = ctrl.effect(name);
        if (!fx) {
            return "ERROR:CTRL_MASTER has no '" + name +
                "' control -- re-run the rig builder to refresh it.";
        }
        todo.push([fx, value]);
    }
    app.beginUndoGroup("E's Char Rig: panel controls");
    for (j = 0; j < todo.length; j++) {
        todo[j][0].property(1).setValue(todo[j][1]);
    }
    app.endUndoGroup();
    return "OK:" + todo.length;
}
