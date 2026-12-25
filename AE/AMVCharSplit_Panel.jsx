/*
 * AMVCharSplit for After Effects - ScriptUI dockable panel (MVP).
 *
 * Install: copy this file to
 *   (Windows) C:\Program Files\Adobe\Adobe After Effects <ver>\Support Files\Scripts\ScriptUI Panels\
 *   (macOS)   /Applications/Adobe After Effects <ver>/Scripts/ScriptUI Panels/
 * then restart AE and open Window > AMVCharSplit_Panel.jsx.
 *
 * What it does:
 *   1. Runs your local AMVCharSplit install
 *        python -m amvcharsplit split <image> -o <result folder>
 *      on a character image you pick - or on the clip currently SELECTED
 *      in the timeline ("Use Selected Clip"): a footage layer resolves to
 *      its file on disk, a composition is rendered to a temp movie first.
 *      AE pauses while the split runs (about 1-2 minutes on CPU).
 *   2. Imports the PNG layers from the result's manifest.json and builds
 *      a comp: every part on its own layer, anchor point AND position set
 *      to the part's pivot (so parts stay aligned but rotate around their
 *      own centres), parenting applied (features -> face, irises ->
 *      eyewhites, strands -> hair base).
 *
 * For the full panel (preview, layer list, Combine / Restore), use the
 * CEP extension in AE/cep-extension/ instead.
 */
(function (thisObj) {
    var isWin = ($.os.indexOf("Windows") !== -1);

    function buildUI(thisObj) {
        var pal = (thisObj instanceof Panel)
            ? thisObj
            : new Window("palette", "AMVCharSplit", undefined,
                         {resizeable: true});
        pal.orientation = "column";
        pal.alignChildren = ["fill", "top"];
        pal.spacing = 8;
        pal.margins = 10;

        pal.add("statictext", undefined, "AMVCharSplit - anime cutout splitter (MVP)");
        var g1 = pal.add("group");
        g1.orientation = "column";
        g1.alignChildren = ["fill", "top"];
        g1.add("statictext", undefined, "Backend folder (installer bundles it in the CEP panel):");
        var bundledBackend = isWin
            ? (($.getenv("APPDATA") || "") +
               "\\Adobe\\CEP\\extensions\\com.amvcharsplit.panel\\backend")
            : "~/Library/Application Support/Adobe/CEP/extensions/" +
              "com.amvcharsplit.panel/backend";
        var toolDir = g1.add("edittext", undefined, bundledBackend);
        toolDir.characters = 42;
        var gPy = pal.add("group");
        gPy.add("statictext", undefined, "Python:");
        var pyCmd = gPy.add("edittext", undefined, isWin ? "py -3" : "python3");
        pyCmd.characters = 12;

        var g2 = pal.add("group");
        g2.add("statictext", undefined, "Image:");
        var srcPath = g2.add("edittext", undefined, "");
        srcPath.characters = 30;
        var btnSrc = g2.add("button", undefined, "Browse...");
        btnSrc.onClick = function () {
            var f = File.openDialog("Pick a character image",
                "Images:*.png;*.jpg;*.jpeg;*.webp");
            if (f) srcPath.text = f.fsName;
        };
        var btnSel = pal.add("button", undefined,
            "Use Selected Clip (timeline selection)");
        btnSel.onClick = function () {
            var r = resolveSelectedClip();
            if (r.error) { alert(r.error); return; }
            srcPath.text = r.path;
            status.text = "Source: " + r.label;
        };

        var chkBg = pal.add("checkbox", undefined, "Remove the background first");
        chkBg.value = true;
        var chkHair = pal.add("checkbox", undefined, "Cut hair strands");
        chkHair.value = true;
        var chkHidden = pal.add("checkbox", undefined,
            "Irises + hidden face parts (redraw what is covered)");
        chkHidden.value = true;
        var chkClean = pal.add("checkbox", undefined,
            "Clean + redraw hidden parts (full stack)");
        chkClean.value = true;
        var chkColor = pal.add("checkbox", undefined,
            "AI colorize (B&W sources only)");
        chkColor.value = false;

        var g3 = pal.add("group");
        g3.add("statictext", undefined, "Upscale first:");
        var ddUp = g3.add("dropdownlist", undefined, ["None", "2x"]);
        ddUp.selection = 0;

        var btnGen = pal.add("button", undefined, "Make Layers (split + build comp)");
        var status = pal.add("statictext", undefined,
            "Local + free: BiRefNet matte + anime face detection, all on your machine.");
        status.characters = 46;

        function outFolder() {
            var f = new File(srcPath.text);
            var base = f.name.replace(/\.[^\.]+$/, "");
            return new Folder(f.parent.fsName + "/" + base + "_Parts");
        }

        btnGen.onClick = function () {
            if (!srcPath.text) { alert("Pick an image first."); return; }
            var out = outFolder();
            var pyText = pyCmd.text.replace(/^\s+|\s+$/g, "");
            var pyRun = (/^[A-Za-z]+ -/.test(pyText) &&
                         !new File(pyText).exists)
                ? '"' + pyText.split(" ")[0] + '" ' +
                  pyText.slice(pyText.indexOf(" ") + 1)
                : '"' + pyText + '"';
            var dirText = toolDir.text.replace(/^\s+|\s+$/g, "");
            if (dirText.indexOf("~/") === 0) {
                dirText = new Folder("~").fsName + dirText.slice(1);
            }
            var run = pyRun + ' -m amvcharsplit split "' +
                      srcPath.text + '" -o "' + out.fsName + '"';
            if (!chkBg.value) run += " --no-remove-bg";
            if (!chkHair.value) run += " --no-cut-hair";
            if (!chkHidden.value) run += " --no-complete-hidden";
            if (chkClean.value) run += " --clean-all";
            if (chkColor.value) run += " --colorize";
            if (ddUp.selection && ddUp.selection.index === 1) run += " --upscale 2";
            var cmd;
            if (isWin) cmd = 'cmd /c "cd /d "' + dirText + '" && ' + run + '"';
            else cmd = 'cd "' + dirText + '" && ' + run;
            status.text = "Splitting... (AE is paused, about 1-2 min)";
            pal.update();
            var res = system.callSystem(cmd);
            /* Loop cycle 5167: a manifest.json already in the
               _Parts folder (from an earlier split of the same
               source) survives a failed split, so its existence
               cannot prove this run worked -- the panel built a
               comp from the stale character and said "Done".
               The backend prints "split": true only after a
               completed split; require it. */
            if (res.indexOf('"split": true') === -1) {
                status.text = "Split did not finish (backend " +
                    dirText + ", Python " + pyText + "). Reinstall " +
                    "with the installer (bundles the backend), or " +
                    "open the CEP panel and click Fix paths " +
                    "(Advanced). Missing packages: " + pyRun +
                    " -m pip install -r \"" + dirText +
                    "/requirements.txt\". Last output: " + res;
                return;
            }
            var manifest = new File(out.fsName + "/manifest.json");
            if (!manifest.exists) {
                status.text = "Finished - manifest.json not found in " +
                    out.fsName + " (backend " + dirText + ", Python " +
                    pyText + "). Reinstall with the installer or " +
                    "click Fix paths in the CEP panel (Advanced).";
                return;
            }
            var built = buildComp(out);
            status.text = built.count > 0
                ? "Done: " + built.count + " layers in comp (" +
                  out.fsName + ")" +
                  (built.problems.length
                      ? " - " + built.problems.length +
                        " import problem(s), see the comp comment"
                      : "")
                : "Split done, but no layers imported - " +
                  (built.problems.length
                      ? built.problems[0]
                      : "see " + out.fsName);
        };

        pal.layout.resize();
        return pal;
    }

    // AE label per taxonomy family (mirrors aeplan.FAMILY_LABELS);
    // red (1) is reserved for problem layers.
    var FAMILY_LABELS = {hair: 10, skin: 6, feature: 13, topwear: 8,
        bottomwear: 14, leg: 15, hosiery: 3, footwear: 12, accessory: 2, scene: 9};

    // Import manifest layers and build the rigged comp.
    // Returns {count, problems}: nothing is silently skipped --
    // missing files/parents, duplicates and empty layers are named
    // in problems and in the comp comment (audit A12).
    /* Loop cycle 5181: mirror of the CEP host's csManifestProblem.
       A missing/corrupt/wrong-shape manifest.json used to throw
       raw here -- and a manifest with no usable canvas threw only
       AFTER every layer file was imported and the undo group
       opened (canvas is read at addComp, below), leaving a
       partial import and an unclosed undo group. Validate the
       shapes the import dereferences before importing anything. */
    function manifestProblem(man) {
        if (!man || typeof man !== "object" || man instanceof Array) {
            return "manifest.json is not a JSON object";
        }
        if (!(man.layers instanceof Array)) {
            return "manifest.json layers is not a list of layer objects";
        }
        for (var i = 0; i < man.layers.length; i++) {
            var rec = man.layers[i];
            if (!rec || typeof rec !== "object" ||
                    rec instanceof Array) {
                return "manifest.json layer " + (i + 1) +
                    " is not a layer object";
            }
            /* Loop cycle 5184: a layer with no usable name/file
               passed this validator, then threw mid-build (lay
               name / File path built from undefined) after
               earlier layers imported; ae-check names both. */
            if (typeof rec.name !== "string" || !rec.name ||
                    typeof rec.file !== "string" || !rec.file) {
                return "manifest.json layer " + (i + 1) +
                    " has no usable name/file";
            }
        }
        if (!man.canvas || typeof man.canvas.width !== "number" ||
                typeof man.canvas.height !== "number" ||
                !(man.canvas.width > 0) ||
                !(man.canvas.height > 0) ||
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
    var REF_BASES = {"hair strand": true, "front hair": true, "back hair": true, "hair base": true, "face": true, "neck": true, "ear": true, "iris": true, "eyewhite": true, "eyelash": true, "eyebrow": true, "nose": true, "mouth": true, "blush": true, "arm": true, "hands": true, "leg": true, "sleeve": true, "topwear": true, "collar": true, "bodice": true, "bottomwear": true, "belt": true, "footwear": true, "glasses": true, "headwear": true, "prop": true, "background": true, "handwear": true, "hosiery": true, "accessory": true};
    var REF_ALIASES = {"skirt": "bottomwear",
        "ears": "ear", "legs": "leg"};
    function refBaseOf(rest) {
        var side = "", piece = "", m = rest.match(
            /^(.*?)(?: piece)? ([0-9]+)$/);
        if (m && m[2].length <= 6 && parseInt(m[2], 10) >= 1 &&
                (REF_BASES[m[1]] || REF_ALIASES[m[1]] ||
                 REF_BASES[m[1].split("-").slice(0, -1).join("-")] ||
                 REF_ALIASES[m[1].split("-").slice(0, -1).join("-")])) {
            rest = m[1]; piece = String(parseInt(m[2], 10));
        }
        if (rest.slice(-2) === "-l" || rest.slice(-2) === "-r") {
            side = rest.slice(-1); rest = rest.slice(0, -2);
        }
        var base = REF_ALIASES[rest] || rest;
        return REF_BASES[base]
            ? {base: base, side: side, piece: piece} : null;
    }
    function refIdentity(name) {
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
                if (refBaseOf(cand)) { view = views[vi]; rest = cand; }
                break;
            }
        }
        var parsed = refBaseOf(rest);
        if (!parsed) return null;
        return view + "|" + parsed.base + "|" + parsed.side + "|" +
            parsed.piece + "|" + inpainted;
    }
    function resolveRef(ref, firstAe) {
        if (firstAe.hasOwnProperty(ref)) {
            return {target: firstAe[ref], ambiguous: false};
        }
        var ident = refIdentity(ref), candidates = [], name;
        if (ident === null) return {target: null, ambiguous: false};
        for (name in firstAe) {
            if (firstAe.hasOwnProperty(name) &&
                    refIdentity(name) === ident) {
                candidates.push(firstAe[name]);
            }
        }
        if (candidates.length === 1) {
            return {target: candidates[0], ambiguous: false};
        }
        return {target: null, ambiguous: candidates.length > 1};
    }

    // Loop cycle 5258: label family derives from the layer
    // NAME through the taxonomy, mirroring aeplan._family_of.
    // Reading only rec.taxonomy.family left every layer
    // without a stored record (most stored layers) unlabelled
    // while ae-check promised family colours, and obeyed a
    // stale/hand-edited record over the name. A recorded
    // family that disagrees is named, never obeyed.
    var FAMILY_OF_BASE = {"hair strand": "hair", "front hair": "hair", "back hair": "hair", "hair base": "hair", "face": "skin", "neck": "skin", "ear": "skin", "iris": "feature", "eyewhite": "feature", "eyelash": "feature", "eyebrow": "feature", "nose": "feature", "mouth": "feature", "blush": "feature", "arm": "skin", "hands": "skin", "leg": "leg", "sleeve": "topwear", "topwear": "topwear", "collar": "topwear", "bodice": "topwear", "bottomwear": "bottomwear", "belt": "footwear", "footwear": "footwear", "glasses": "accessory", "headwear": "accessory", "prop": "scene", "background": "scene", "handwear": "skin", "hosiery": "hosiery", "accessory": "accessory"};
    function familyOf(name) {
        var ident = refIdentity(name);
        if (!ident && typeof name === "string") {
            // Loop cycle 5297: retry past a "view N" sheet
            // label, mirroring aeplan._section_name -- a
            // numbered extra front pose ("view 2 face") is
            // that section, not an unknown class.
            var m = name.match(/^view ([0-9]+) (.+)$/i);
            if (m) ident = refIdentity(m[2]);
        }
        return ident ? FAMILY_OF_BASE[ident.split("|")[1]] : null;
    }

    // Loop cycle 5297: mirror of aeplan._unknown_problem --
    // an unknown-only section (bare "hair", "faceplate")
    // imported here named only "unknown taxonomy class (no
    // label colour)" with label 0, while a joined piece
    // (5281) and Rig.jsx/CEP/crop/contact all mark it red.
    // Named record-level in the first pass (beside a missing
    // file too) and red-labelled; scene/alias/known-twin/
    // recorded-gap/view-N sections stay clean.
    function unknownProblem(rec) {
        if (typeof rec.name !== "string") return null;
        if (refIdentity(rec.name)) return null;
        var m = rec.name.match(/^view ([0-9]+) (.+)$/i);
        if (m && refIdentity(m[2])) return null;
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
    function taxonomyProblem(rec) {
        if (!("taxonomy" in rec) || rec.taxonomy === null) {
            return null;
        }
        var tax = rec.taxonomy;
        if (typeof tax !== "object" || tax instanceof Array) {
            return "taxonomy is not an object " +
                "(label colour from the layer name)";
        }
        var ident = refIdentity(rec.name);
        if (!ident && typeof rec.name === "string") {
            var vm = rec.name.match(/^view ([0-9]+) (.+)$/i);
            if (vm) ident = refIdentity(vm[2]);
        }
        var wantClass = ident ? ident.split("|")[1] : null;
        var wantFamily = wantClass
            ? FAMILY_OF_BASE[wantClass] : null;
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
                recorded = REF_ALIASES[low] || low;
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
    function combinedProblem(rec) {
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

    function buildComp(outFolderObj) {
        var mf = new File(outFolderObj.fsName + "/manifest.json");
        var problems = [];
        if (!mf.exists) {
            problems.push("no manifest.json in " +
                outFolderObj.fsName + " -- nothing was imported");
            return {count: 0, problems: problems};
        }
        mf.open("r");
        var man = null;
        try { man = eval("(" + mf.read() + ")"); }
        catch (eParse) { man = null; }
        mf.close();
        var manProblem = man ? manifestProblem(man)
            : "manifest.json could not be parsed";
        if (manProblem) {
            problems.push(manProblem + ", so nothing was " +
                "imported. Check the folder with: " +
                "python -m amvcharsplit ae-check <result folder> " +
                "(re-split or Restore if the manifest is damaged).");
            return {count: 0, problems: problems};
        }
        var dir = outFolderObj.fsName;
        // Loop cycle 5177: refuse a multi-view sheet root before
        // importing anything -- it stacks every figure on the
        // root's downscaled overview canvas, not one character
        // (rigging a sheet root was refused in cycle 5174;
        // ae-check said "no problems" for the stored sheet).
        // Each view's own full-scale folder is the importable
        // copy. Mirrors aeplan._sheet_problem.
        if (man.views && man.views.length) {
            var sheetLabels = [], sheetFolders = [], vi;
            for (vi = 0; vi < man.views.length; vi++) {
                if (man.views[vi] && man.views[vi].label) {
                    sheetLabels.push(man.views[vi].label);
                    sheetFolders.push("views/" + man.views[vi].label);
                }
            }
            if (sheetLabels.length) {
                problems.push(
                    "multi-view sheet result (views: " +
                    sheetLabels.join(", ") + "): importing this " +
                    "folder stacks every figure on the sheet " +
                    "root's downscaled overview canvas, not one " +
                    "character -- import a view's own folder " +
                    "instead: " + sheetFolders.join(", "));
                return {count: 0, problems: problems};
            }
        }
        app.beginUndoGroup("AMVCharSplit: build comp");
        var folder = app.project.items.addFolder(outFolderObj.name);
        var items = {}, aeNames = [], firstAe = {}, used = {};
        var i, rec, f, item;
        for (i = 0; i < man.layers.length; i++) {
            rec = man.layers[i];
            var aeName = rec.name;
            if (used[aeName]) {
                aeName = rec.name + " [" + (rec.id || "dupe") + "]";
                problems.push("duplicate layer name '" + rec.name +
                              "' imported as '" + aeName + "'");
            }
            used[aeName] = true;
            aeNames.push(aeName);
            if (!firstAe[rec.name]) firstAe[rec.name] = aeName;
            var joinProblem0 = combinedProblem(rec);
            if (joinProblem0) {
                problems.push("layer '" + rec.name + "': " +
                    joinProblem0);
            }
            var unknownProblem0 = unknownProblem(rec);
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
            // exists is not importable (loop cycle 5185): a
            // directory sitting where the PNG should be and a
            // zero-length file both pass exists, and importFile
            // throws on them -- and on any corrupt file --
            // mid-build, after the undo group opened and earlier
            // layers imported, leaving a partial import. ae-check
            // names these files; here they are skipped with a
            // named problem, like a missing file.
            if (new Folder(dir + "/" + rec.file).exists ||
                    f.length === 0) {
                problems.push("layer '" + rec.name + "': file " +
                              rec.file + " is a directory or " +
                              "empty, not an image (not imported; " +
                              "run ae-check on this folder)");
                continue;
            }
            try {
                item = app.project.importFile(new ImportOptions(f));
            } catch (eImport) {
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
        var comp = app.project.items.addComp(outFolderObj.name + "_comp",
            man.canvas.width, man.canvas.height, 1, 10, 30);
        comp.parentFolder = folder;
        var added = {}, count = 0;
        // Stack order back-to-front, mirroring aeplan.plan_import:
        // composite_order first (a late-carve layer is appended to
        // man.layers but inserted into composite_order, so raw
        // manifest order is NOT stack order), remaining layers by
        // z ascending. Where layers.add() drops a new layer in the
        // stack is not relied on -- the old reverse-manifest loop
        // and the rig importer's back-to-front loop cannot both be
        // right under one add() semantics, and one of them stacked
        // the character inside-out. Instead every layer is moved
        // to the beginning in back-to-front order after adding, so
        // the frontmost layer ends on top either way.
        var stackIdx = [], placed = {}, compOrder =
            man.composite_order || [], k, j;
        for (k = 0; k < compOrder.length; k++) {
            var resolved = resolveRef(compOrder[k], firstAe);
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
            if (!items[aeNames[i]]) continue;
            var lay = comp.layers.add(items[aeNames[i]]);
            lay.name = aeNames[i];
            var fam = familyOf(rec.name);
            var taxProblem = taxonomyProblem(rec);
            if (taxProblem) {
                problems.push("layer '" + rec.name + "': " +
                    taxProblem);
            }
            var joinProblem = combinedProblem(rec);
            var unknownProblem = unknownProblem(rec);
            lay.label = (rec.pixels === 0 || joinProblem ||
                unknownProblem)
                ? 1 : (FAMILY_LABELS[fam] || 0);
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
        for (i = 0; i < man.layers.length; i++) {
            rec = man.layers[i];
            if (!rec.parent || !added[aeNames[i]]) continue;
            var resolvedP = resolveRef(rec.parent, firstAe);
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
                    problems.push("layer '" + rec.name +
                                  "': parenting to '" + rec.parent +
                                  "' failed (" + e.toString() + ")");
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
            /* malformed pivot = the no-pivot problem below, not a
               mid-build setValue throw (loop cycle 5181) */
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
        comp.comment = "AMVCharSplit AE import: " + count +
            " layer(s) planned of " + man.layers.length +
            " in the manifest\n" +
            (problems.length
                ? problems.length + " problem(s):\n  - " +
                  problems.join("\n  - ")
                : "no problems: every layer imports as named");
        app.endUndoGroup();
        return {count: count, problems: problems};
    }

    // Resolve the layer selected in the active comp's timeline to a
    // source file. Footage -> its file on disk. Composition -> rendered
    // to a temp movie via the render queue. Anything else -> error.
    function resolveSelectedClip() {
        var comp = app.project.activeItem;
        if (!(comp instanceof CompItem))
            return {error: "Open a composition and select a layer in " +
                           "the timeline first."};
        var sel = comp.selectedLayers;
        if (!sel || sel.length === 0)
            return {error: "No layer is selected in the active composition."};
        var layer = sel[0];
        var src = layer.source;
        if (src instanceof FootageItem) {
            if (src.file)
                return {path: src.file.fsName,
                        label: layer.name + " (" + src.name + ")"};
            return {error: "The selected layer's footage has no file on " +
                           "disk. Pick a file instead."};
        }
        if (src instanceof CompItem) {
            var safe = src.name.replace(/[^\w\- ]+/g, "_");
            var tmp = new File(Folder.temp.fsName +
                               "/AMVCharSplit_" + safe + ".mov");
            var rqItem = null;
            try {
                rqItem = app.project.renderQueue.items.add(src);
                var om = rqItem.outputModules[1];
                om.file = tmp;
                app.project.renderQueue.render();
                rqItem.remove();
                if (tmp.exists)
                    return {path: tmp.fsName,
                            label: layer.name + " (rendered comp: " + src.name + ")"};
                return {error: "Rendering the selected composition did " +
                               "not produce a file."};
            } catch (e) {
                try { if (rqItem) rqItem.remove(); } catch (e3) {}
                return {error: "Could not render the selected composition: " +
                               e.toString()};
            }
        }
        return {error: "The selected layer is not footage or a composition. " +
                       "Select the character image layer or a precomp."};
    }

    var panel = buildUI(thisObj);
    if (panel instanceof Window) {
        panel.center();
        panel.show();
    }
})(thisObj);
