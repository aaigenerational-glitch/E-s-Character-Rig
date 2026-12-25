/*
 * AMVCharSplit CEP panel logic (MVP).
 * Collects the form, calls the ExtendScript host (Parts_Host.jsx),
 * renders the layer list + preview from the backend's manifest.json.
 * All splitting happens in the local Python backend:
 *   python -m amvcharsplit split|combine
 */
(function () {
    var cs = new CSInterface();
    var state = { resultDir: "", manifest: null, compName: "", selected: "" };

    function val(id) { return document.getElementById(id).value.trim(); }
    function chk(id) { return document.getElementById(id).checked; }
    function status(t) { document.getElementById("status").textContent = t; }
    function fileUrl(p) { return "file://" + encodeURI(p.replace(/\\/g, "/")); }
    function esc(s) { return s.replace(/&/g, "&amp;").replace(/</g, "&lt;"); }

    function evalHost(expr) {
        return new Promise(function (resolve) { cs.evalScript(expr, resolve); });
    }
    /* Escape for an ExtendScript string literal: a Windows path
       C:\\Users\\... passed raw would lose its backslashes to
       escape parsing in the host. */
    function q(s) {
        return '"' + String(s).replace(/\\/g, "\\\\")
                               .replace(/"/g, '\\"') + '"';
    }

    // ---- backend / Python paths --------------------------------------
    // The installer bundles the Python backend inside this extension
    // (backend/) and writes settings.json {toolDir, python} beside
    // it. Blank fields mean auto: the host resolver finds the
    // bundled backend and a working Python (py launcher first on
    // Windows, where bare python3 is usually the Store stub).
    var isWin = /Win/.test(navigator.platform || "") ||
                /Windows/.test(navigator.userAgent || "");
    function extPath() {
        try {
            if (typeof SystemPath !== "undefined" &&
                    cs.getSystemPath) {
                return cs.getSystemPath(SystemPath.EXTENSION) || "";
            }
        } catch (e) { /* not running inside CEP */ }
        return "";
    }
    function settingsPath() {
        var ext = extPath();
        return ext ? ext.replace(/\/+$/, "") + "/settings.json" : "";
    }
    function saveSettings() {
        var path = settingsPath();
        if (!path || !window.cep || !window.cep.fs) { return; }
        try {
            window.cep.fs.writeFile(path, JSON.stringify(
                {toolDir: val("toolDir"), python: val("py")}, null, 2));
        } catch (e) { /* fields still work for this session */ }
    }
    function loadSettings() {
        var path = settingsPath();
        if (!path || !window.cep || !window.cep.fs) { return false; }
        try {
            var res = window.cep.fs.readFile(path);
            if (!res || res.err || !res.data) { return false; }
            var cfg = JSON.parse(res.data);
            if (cfg.toolDir) {
                document.getElementById("toolDir").value = cfg.toolDir;
            }
            if (cfg.python || cfg.py) {
                document.getElementById("py").value =
                    cfg.python || cfg.py;
            }
            return true;
        } catch (e) { return false; }
    }
    function pathsInfo(t) {
        var el = document.getElementById("pathsInfo");
        if (el) { el.textContent = t; }
    }
    function fixPaths() {
        status("Finding the backend folder and Python...");
        var args = [val("toolDir"), val("py")].join("|");
        return evalHost("csFixPaths(" + q(args) + ")").then(
            function (res) {
                res = String(res || "");
                if (res.indexOf("OK:") === 0) {
                    var parts = res.slice(3).split("|");
                    document.getElementById("toolDir").value = parts[0];
                    document.getElementById("py").value = parts[1] || "";
                    saveSettings();
                    var msg = "Paths OK: backend " + parts[0] +
                        ", Python " + (parts[1] || "") +
                        (parts[2] ? " (" + parts.slice(2).join("|") +
                                    ")" : "") + ".";
                    pathsInfo(msg);
                    status(msg);
                } else {
                    var err = res.replace(/^ERROR:/, "") ||
                        "Fix paths failed (no answer from the host).";
                    pathsInfo(err);
                    status(err);
                }
            });
    }
    ["fixPaths", "fixPathsStatus"].forEach(function (id) {
        var btn = document.getElementById(id);
        if (btn) { btn.addEventListener("click", fixPaths); }
    });
    ["toolDir", "py"].forEach(function (id) {
        document.getElementById(id).addEventListener(
            "change", saveSettings);
    });
    document.getElementById("py").placeholder =
        isWin ? "auto (py -3)" : "auto (python3)";
    loadSettings();
    (function () {
        var dir = val("toolDir"), py = val("py");
        var dirBroken = !dir || dir === "~/AMVCharSplit" ||
            dir === "C:\\AMVCharSplit" || dir === "C:/AMVCharSplit";
        var pyBroken = !py || (isWin && py.toLowerCase() === "python3");
        if (dirBroken || pyBroken) {
            fixPaths();
        } else {
            pathsInfo("Backend " + dir + ", Python " + py +
                      " (from settings.json). Fix paths re-checks.");
        }
    })();

    // ---- source picking -------------------------------------------------
    document.getElementById("browse").addEventListener("click", function () {
        var res = window.cep.fs.showOpenDialog(false, false,
            "Pick a character image", "", ["png", "jpg", "jpeg", "webp"]);
        if (res && res.data && res.data.length) {
            document.getElementById("src").value = res.data[0];
        }
    });
    document.getElementById("sel").addEventListener("click", function () {
        status("Resolving the selected timeline layer...");
        evalHost("csSelectedSource()").then(function (res) {
            if (res.indexOf("OK:") === 0) {
                document.getElementById("src").value = res.slice(3);
                status("Source set from the timeline selection.");
            } else {
                status(res.replace(/^ERROR:/, ""));
            }
        });
    });

    // ---- generate ---------------------------------------------------------
    function generateArgs() {
        return [val("toolDir"), val("py"), val("src"),
                chk("removeBg") ? "1" : "0",
                chk("cutHair") ? "1" : "0",
                chk("completeHidden") ? "1" : "0",
                val("upscale") || "1",
                val("underlap") || "6",
                val("lineSens") || "1.0",
                chk("colorize") ? "1" : "0",
                chk("cleanAll") ? "1" : "0",
                chk("removeWeapon") ? "0" : "1",
                chk("viewSide") ? "side" :
                    (chk("viewBack") ? "back" : "front")].join("|");
    }

    function refreshFromManifest(dir) {
        return evalHost("csReadManifest(" + q(dir) + ")").then(function (res) {
            if (res.indexOf("ERROR:") === 0) { status(res.slice(6)); return false; }
            try { state.manifest = JSON.parse(res); }
            catch (e) { status("Could not parse manifest.json."); return false; }
            /* Loop cycle 5181: a parseable but wrong-shape manifest
               (list, layers not a list) crashed renderLayers on
               .layers.length; the host importer refuses these
               before importing, mirror it here. */
            if (!state.manifest || typeof state.manifest !== "object" ||
                    !Array.isArray(state.manifest.layers)) {
                state.manifest = null;
                status("manifest.json is not a usable split manifest " +
                       "(check the folder with ae-check).");
                return false;
            }
            state.resultDir = dir;
            renderLayers();
            showAll();
            return true;
        });
    }

    function buildAndRefresh(dir) {
        status("Building the comp in After Effects...");
        return evalHost("csBuildComp(" + q(dir) + ")").then(function (res) {
            if (res.indexOf("OK:") === 0) {
                state.compName = res.slice(3).split(":")[0];
                return refreshFromManifest(dir).then(function () {
                    var tail = res.replace(/^OK:[^:]+:/, "").split("|");
                    status(tail[0] + " layers are in After Effects." +
                           (tail[1] ? " " + tail[1] + "." : ""));
                });
            }
            status(res.replace(/^ERROR:/, ""));
        });
    }

    document.getElementById("oneClick").addEventListener("click", function () {
        document.getElementById("cleanAll").checked = true;
        document.getElementById("make").click();
    });
    document.getElementById("make").addEventListener("click", function () {
        if (!val("src")) { status("Pick an image first (or select a layer and leave it blank via 'Use selected timeline layer')."); return; }
        status("Splitting... AE is paused; this takes about 1–2 minutes.");
        evalHost("csGenerate(" + q(generateArgs()) + ")").then(function (res) {
            if (res.indexOf("OK:") === 0) { buildAndRefresh(res.slice(3)); }
            else { status(res.replace(/^ERROR:/, "")); }
        });
    });

    // ---- layer list + preview ---------------------------------------------
    /* Loop cycle 5293: mirror of aeplan._joined_problem (5281) /
       the host importer's csCombinedProblem -- the layer list
       showed only name + kind, so a join recorded under a KNOWN
       name ("face" combined_from face+neck, kind "cutout")
       listed and previewed as that clean section; kind
       "combined" alone at least read combined.  Several
       distinct constituents, or kind "combined" without a
       single constituent; a single-constituent combine is a
       rename and stays clean.  The row and the preview title
       name the join; combining/restoring is unchanged. */
    function combinedProblem(rec) {
        var cons = rec.combined_from;
        var isList = Array.isArray(cons);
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

    /* Loop cycle 5296: mirror of aeplan._unknown_problem
       (5295) / Rig.jsx unknownProblem -- the joined badge
       above only fires on a recorded combine, so an unknown
       section with no combine record (bare "hair", "front
       hair combined" kind "cutout", "faceplate") still listed
       and previewed as a clean section here, the last surface
       that did not name it (aeplan, both JSX importers, the
       crop/contact sheets and Rig.jsx all do).  Taxonomy
       identity mirrors the Panel importer's refIdentity
       (cycle 5250): aliases, scene plates, known _inpainted
       twins, recorded gaps and a view-N label of a known
       section stay clean; an unknown joined layer carries
       both reasons. */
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
    function unknownProblem(rec) {
        if (typeof rec.name !== "string") return null;
        if (refIdentity(rec.name)) return null;
        var m = rec.name.match(/^view ([0-9]+) (.+)$/i);
        if (m && refIdentity(m[2])) return null;
        return "unknown section (combined/lookalike name, " +
            "pixels unaccounted)";
    }

    function renderLayers() {
        var box = document.getElementById("layers");
        box.innerHTML = "";
        if (!state.manifest) { return; }
        document.getElementById("layerCount").textContent =
            "(" + state.manifest.layers.length + ")";
        state.manifest.layers.slice().sort(function (a, b) { return b.z - a.z; })
            .forEach(function (rec) {
                var row = document.createElement("div");
                row.className = "lrow" + (rec.name === state.selected ? " sel" : "");
                var cb = document.createElement("input");
                cb.type = "checkbox"; cb.className = "mergeChk";
                cb.value = rec.name;
                cb.addEventListener("click", function (ev) { ev.stopPropagation(); });
                var img = document.createElement("img");
                img.src = fileUrl(state.resultDir + "/" + rec.file);
                var nm = document.createElement("div");
                nm.className = "nm"; nm.textContent = rec.name;
                var kind = document.createElement("div");
                kind.className = "kind"; kind.textContent = rec.kind;
                row.appendChild(cb); row.appendChild(img);
                row.appendChild(nm); row.appendChild(kind);
                var joinProblem = combinedProblem(rec);
                if (joinProblem) {
                    row.className += " joined";
                    row.title = joinProblem;
                    var join = document.createElement("div");
                    join.className = "join";
                    join.textContent = joinProblem;
                    row.appendChild(join);
                }
                var unknownWhy = unknownProblem(rec);
                if (unknownWhy) {
                    row.className += " unknown";
                    row.title = row.title
                        ? row.title + "; " + unknownWhy
                        : unknownWhy;
                    var unk = document.createElement("div");
                    unk.className = "join unknown-badge";
                    unk.textContent = unknownWhy;
                    row.appendChild(unk);
                }
                row.addEventListener("click", function () { selectLayer(rec); });
                box.appendChild(row);
            });
    }

    function showPreview(rec) {
        var img = document.getElementById("previewImg");
        var ctx = document.getElementById("previewCtx");
        var joinProblem = combinedProblem(rec);
        var unknownWhy = unknownProblem(rec);
        document.getElementById("previewName").textContent =
            rec.name + (joinProblem ? " -- " + joinProblem : "") +
            (unknownWhy ? " -- " + unknownWhy : "");
        ctx.src = chk("showCtx") ? fileUrl(state.resultDir + "/preview_all.png") : "";
        img.src = fileUrl(state.resultDir + "/" + rec.file);
        applyZoom(rec);
    }
    function applyZoom(rec) {
        var img = document.getElementById("previewImg");
        var ctx = document.getElementById("previewCtx");
        var W = state.manifest.canvas.width, H = state.manifest.canvas.height;
        if (chk("zoomPiece") && rec.bbox) {
            var bw = rec.bbox[2] - rec.bbox[0], bh = rec.bbox[3] - rec.bbox[1];
            var z = Math.min(280 / Math.max(bw, 1), 280 / Math.max(bh, 1));
            z = Math.max(1, Math.min(z, 5));
            var ox = ((rec.bbox[0] + bw / 2) / W * 100).toFixed(1) + "%";
            var oy = ((rec.bbox[1] + bh / 2) / H * 100).toFixed(1) + "%";
            [img, ctx].forEach(function (el) {
                el.style.transformOrigin = ox + " " + oy;
                el.style.transform = "translate(-50%,-50%) scale(" + z + ")";
            });
        } else {
            [img, ctx].forEach(function (el) {
                el.style.transform = "translate(-50%,-50%)";
            });
        }
    }
    function showAll() {
        state.selected = "";
        var img = document.getElementById("previewImg");
        document.getElementById("previewCtx").src = "";
        img.style.transform = "translate(-50%,-50%)";
        img.src = fileUrl(state.resultDir + "/preview_all.png");
        document.getElementById("previewName").textContent = "All layers together";
        renderLayersSelection();
    }
    function renderLayersSelection() {
        Array.prototype.forEach.call(document.querySelectorAll(".lrow"),
            function (r) { r.classList.remove("sel"); });
    }
    function selectLayer(rec) {
        state.selected = rec.name;
        showPreview(rec);
        renderLayersSelection();
        Array.prototype.forEach.call(document.querySelectorAll(".lrow"),
            function (r) {
                if (r.querySelector(".nm").textContent === rec.name) {
                    r.classList.add("sel");
                }
            });
        if (state.compName) {
            evalHost("csSelectLayer(" + q(state.compName + "|" + rec.name) + ")");
        }
    }
    document.getElementById("zoomPiece").addEventListener("change", function () {
        var rec = findLayer(state.selected);
        if (rec) { showPreview(rec); }
    });
    document.getElementById("showCtx").addEventListener("change", function () {
        var rec = findLayer(state.selected);
        if (rec) { showPreview(rec); }
    });
    function findLayer(name) {
        if (!state.manifest) { return null; }
        for (var i = 0; i < state.manifest.layers.length; i++) {
            if (state.manifest.layers[i].name === name) {
                return state.manifest.layers[i];
            }
        }
        return null;
    }

    // ---- character finder -------------------------------------------------
    document.getElementById("findChars").addEventListener("click", function () {
        if (!val("src")) { status("Pick an image or manga panel first."); return; }
        status("Finding characters... AE is paused.");
        var args = [val("toolDir"), val("py"), val("src"),
                    val("detModel"), val("kpModel"),
                    val("samEnc"), val("samDec")].join("|");
        evalHost("csFindCharacters(" + q(args) + ")").then(function (res) {
            if (res.indexOf("OK:") !== 0) {
                status(res.replace(/^ERROR:/, "")); return;
            }
            var dir = res.slice(3);
            evalHost("csReadCharacters(" + q(dir) + ")").then(function (txt) {
                var doc;
                try { doc = JSON.parse(txt); }
                catch (e) { status("Could not parse characters.json."); return; }
                renderCandidates(dir, doc);
            });
        });
    });

    function renderCandidates(dir, doc) {
        var box = document.getElementById("candidates");
        box.innerHTML = "";
        var chars = (doc && doc.characters) || [];
        if (!chars.length) {
            status("No characters found in that image."); return;
        }
        status(chars.length + " character(s) found. Click the one " +
               "to cut / clean / rig, then Make Layers.");
        chars.forEach(function (rec) {
            var cell = document.createElement("div");
            cell.style.cssText = "width:72px;text-align:center;cursor:pointer;" +
                "border:1px solid #444;padding:3px;background:#2c2c2c";
            cell.title = "Character " + rec.index + " (" + rec.source +
                         ", score " + rec.score + ")";
            var img = document.createElement("img");
            img.src = fileUrl(dir + "/" + rec.thumb);
            img.style.cssText = "width:66px;height:88px;object-fit:contain;" +
                "background:repeating-conic-gradient(#4a4a4a 0% 25%,#333 0% 50%) 0 0/8px 8px";
            var cap = document.createElement("div");
            cap.textContent = rec.index;
            cell.appendChild(img); cell.appendChild(cap);
            cell.addEventListener("click", function () {
                document.getElementById("src").value =
                    dir + "/" + rec.cutout;
                Array.prototype.forEach.call(box.children, function (c) {
                    c.style.borderColor = "#444";
                });
                cell.style.borderColor = "#1473e6";
                status("Character " + rec.index + " selected. " +
                       "Make Layers will cut / clean / rig this one.");
            });
            box.appendChild(cell);
        });
    }

    // ---- layer list buttons --------------------------------------------------
    document.getElementById("btnAll").addEventListener("click", showAll);

    document.getElementById("btnRestore").addEventListener("click", function () {
        if (!state.resultDir) { status("Nothing to restore yet."); return; }
        var rargs = [state.resultDir, val("toolDir"), val("py")].join("|");
        evalHost("csRestore(" + q(rargs) + ")").then(function (res) {
            if (res.indexOf("OK:") === 0) { buildAndRefresh(state.resultDir); }
            else { status(res.replace(/^ERROR:/, "")); }
        });
    });

    document.getElementById("btnCombine").addEventListener("click", function () {
        var names = Array.prototype.slice
            .call(document.querySelectorAll(".mergeChk:checked"))
            .map(function (cb) { return cb.value; });
        if (names.length < 2) { status("Tick at least two layers to combine."); return; }
        var merged = val("mergeName") || names.join("+").replace(/ /g, "");
        var args = [state.resultDir, names.join(","), merged,
                    val("toolDir"), val("py")].join("|");
        status("Combining " + names.join(" + ") + "...");
        evalHost("csCombine(" + q(args) + ")").then(function (res) {
            if (res.indexOf("OK:") === 0) { buildAndRefresh(state.resultDir); }
            else { status(res.replace(/^ERROR:/, "")); }
        });
    });

    document.getElementById("btnCutHair").addEventListener("click", function () {
        if (!state.resultDir || !state.manifest) { status("Make layers first."); return; }
        if (state.manifest.settings && state.manifest.settings.cut_hair) {
            status("Hair strands are already cut for this result. Re-run Make Layers after changing options to re-cut.");
            return;
        }
        document.getElementById("cutHair").checked = true;
        document.getElementById("make").click();
    });

    // ---- earlier results -------------------------------------------------------
    document.getElementById("openEarlier").addEventListener("click", function () {
        var res = window.cep.fs.showOpenDialog(false, true,
            "Pick a CharSplit result folder", "", null);
        if (res && res.data && res.data.length) {
            buildAndRefresh(res.data[0]);
        }
    });
    document.getElementById("openFolder").addEventListener("click", function () {
        if (!state.resultDir) { status("No result folder yet."); return; }
        evalHost("csOpenFolder(" + q(state.resultDir) + ")");
    });
})();

    // E's Char Rig outside sections: Cut / Clean-Redraw / Rig /
    // Hair Physics / Animate / QA-Export. One panel visible at a time.
    (function () {
        var tabs = document.querySelectorAll("#tabs .tab");
        function show(name) {
            for (var i = 0; i < tabs.length; i++) {
                tabs[i].className = "tab" +
                    (tabs[i].getAttribute("data-tab") === name ? " on" : "");
            }
            var panels = document.querySelectorAll("[data-panel]");
            for (var j = 0; j < panels.length; j++) {
                panels[j].hidden =
                    panels[j].getAttribute("data-panel") !== name;
            }
        }
        for (var i = 0; i < tabs.length; i++) {
            tabs[i].addEventListener("click", function () {
                show(this.getAttribute("data-tab"));
            });
        }
    })();

    // Hair Physics presets + manual wind, Animate master trims.
    // Values mirror rig.py WIND_PRESETS (parity-tested); a preset
    // never touches Wind Direction / Wind Seed -- manual override
    // wins, same rule as rig.apply_wind_preset.
    (function () {
        var cs = new CSInterface();
        function q(s) { return '"' + String(s).replace(/"/g, "") + '"'; }
        function status(t) {
            document.getElementById("status").textContent = t;
        }
        function evalHost(expr) {
            return new Promise(function (resolve) {
                cs.evalScript(expr, resolve);
            });
        }
        var PRESETS = {
            "Still": {"Wind Strength": 0, "Wind Gust": 0,
                      "Wind Turbulence": 0, "Master Amp": 100},
            "Soft": {"Wind Strength": 20, "Wind Gust": 15,
                     "Wind Turbulence": 10, "Master Amp": 100},
            "Normal": {"Wind Strength": 40, "Wind Gust": 25,
                       "Wind Turbulence": 25, "Master Amp": 100},
            "Windy": {"Wind Strength": 70, "Wind Gust": 45,
                      "Wind Turbulence": 50, "Master Amp": 110},
            "Storm": {"Wind Strength": 100, "Wind Gust": 70,
                      "Wind Turbulence": 85, "Master Amp": 125}
        };
        function send(map, label) {
            var parts = [];
            for (var k in map) {
                if (map.hasOwnProperty(k)) { parts.push(k + "=" + map[k]); }
            }
            evalHost("csSetControls(" + q(parts.join("|")) + ")")
                .then(function (res) {
                    status(res && res.indexOf("OK") === 0
                        ? label + " applied to CTRL_MASTER."
                        : String(res).replace(/^ERROR:/, ""));
                });
        }
        function num(id) {
            var v = parseFloat(document.getElementById(id).value);
            return isNaN(v) ? 0 : v;
        }
        var btns = document.querySelectorAll("#windPresets button");
        for (var i = 0; i < btns.length; i++) {
            btns[i].addEventListener("click", function () {
                var name = this.getAttribute("data-preset");
                var p = PRESETS[name];
                document.getElementById("windStr").value = p["Wind Strength"];
                document.getElementById("windGust").value = p["Wind Gust"];
                document.getElementById("windTurb").value = p["Wind Turbulence"];
                document.getElementById("masterAmp").value = p["Master Amp"];
                send(p, "Wind preset " + name);
            });
        }
        document.getElementById("applyWind").addEventListener("click", function () {
            send({"Wind Direction": num("windDir"),
                  "Wind Strength": num("windStr"),
                  "Wind Gust": num("windGust"),
                  "Wind Turbulence": num("windTurb"),
                  "Wind Seed": num("windSeed")}, "Wind");
        });
        document.getElementById("applyAnimate").addEventListener("click", function () {
            send({"Hair Physics":
                      document.getElementById("hairPhysicsOn").checked ? 1 : 0,
                  "Master Amp": num("masterAmp"),
                  "Master Freq": num("masterFreq"),
                  "Master Delay": num("masterDelay"),
                  "Hair Sway": num("hairSway"),
                  "Hair Stiffness": num("hairStiff"),
                  "Idle Sway": num("idleSway")}, "Animate trims");
        });
    })();

    // Update check: compare installed version (client/version.js, stamped
    // by the installer) with VERSION on GitHub main. No token needed.
    // Applying an update is the installer's job (install.ps1 -Update /
    // install.sh --update) so files are never replaced under a live panel.
    (function () {
        var btn = document.getElementById("checkUpdate");
        var info = document.getElementById("updateInfo");
        if (!btn || !info) { return; }
        var local = window.ES_CHAR_RIG_VERSION || "0.0.0";
        info.textContent = "E's Char Rig v" + local;
        function cmp(a, b) {
            var pa = a.split("."), pb = b.split(".");
            for (var i = 0; i < Math.max(pa.length, pb.length); i++) {
                var x = parseInt(pa[i] || "0", 10), y = parseInt(pb[i] || "0", 10);
                if (x < y) { return -1; } if (x > y) { return 1; }
            }
            return 0;
        }
        btn.addEventListener("click", function () {
            info.textContent = "Checking GitHub...";
            fetch("https://raw.githubusercontent.com/" +
                  "aaigenerational-glitch/E-s-Character-Rig/main/VERSION")
                .then(function (r) {
                    if (!r.ok) { throw new Error("HTTP " + r.status); }
                    return r.text();
                })
                .then(function (t) {
                    var remote = t.trim();
                    info.textContent = cmp(remote, local) > 0
                        ? "Update available: v" + remote + " (installed v" +
                          local + "). Run the installer with -Update " +
                          "(Windows) or --update (macOS), then restart AE."
                        : "Up to date: v" + local + " (GitHub v" + remote + ").";
                })
                .catch(function (e) {
                    info.textContent = "Update check failed (" + e.message +
                        "). Installed v" + local + ".";
                });
        });
    })();
