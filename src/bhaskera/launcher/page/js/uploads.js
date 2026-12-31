/* ---- uploads from this computer: files go up in pieces, each written to disk on the cluster as it arrives.
   A piece that fails is sent again from where the file on the cluster ends, so a lost connection costs one piece, not the upload. ---- */
var UP = null,
  UP_BIG = 10 * 2 ** 30,
  UP_PART = /^[A-Za-z0-9][A-Za-z0-9 _.+()=,@-]{0,199}$/;
function switchHtml(id, on, label) {
  /* an on/off switch with its label, in the look of the serve form's switches */
  return (
    '<label class="tgl"><input id="' +
    id +
    '" type="checkbox" role="switch"' +
    (on ? " checked" : "") +
    '><span class="tgl-t" aria-hidden="true"></span><span>' +
    label +
    "</span></label>"
  );
}
function upName(t) {
  return (
    String(t || "")
      .replace(/\.[A-Za-z0-9]+$/, "")
      .replace(/[^A-Za-z0-9_.-]+/g, "-")
      .replace(/^[^A-Za-z0-9]+/, "")
      .slice(0, 64) || "upload"
  );
}
function upPick(kind, list) {
  var files = [],
    skipped = [],
    bad = [];
  Array.prototype.forEach.call(list || [], function (f) {
    var rel =
      f._rel ||
      (f.webkitRelativePath && f.webkitRelativePath.indexOf("/") > 0
        ? f.webkitRelativePath.split("/").slice(1).join("/")
        : f.name);
    var parts = rel.split("/");
    if (
      parts.some(function (p) {
        return p.charAt(0) === ".";
      })
    ) {
      skipped.push(rel);
      return;
    } // .cache, .gitattributes and other hidden files stay behind
    if (
      parts.some(function (p) {
        return !UP_PART.test(p);
      })
    ) {
      bad.push(rel);
      return;
    }
    files.push({ f: f, path: rel, size: f.size });
  });
  var root =
    list && list.root
      ? list.root
      : list && list[0] && list[0].webkitRelativePath
        ? list[0].webkitRelativePath.split("/")[0]
        : files[0]
          ? files[0].path
              .split("/")
              .pop()
              .replace(/\.[^.]*$/, "")
          : "";
  return {
    files: files,
    skipped: skipped,
    bad: bad,
    root: root,
    total: files.reduce(function (a, x) {
      return a + x.size;
    }, 0),
  };
}
function openUpload(kind) {
  if (UP && !UP.over) {
    toast("An upload is already running. Wait for it to finish or cancel it.");
    return;
  }
  var model = kind === "model";
  openAna(
    model ? "Upload a model folder" : "Upload a dataset",
    (model
      ? '<div class="srow"><label class="lbl req" for="up-files">Model</label><div class="updrop" id="up-drop" role="button" tabindex="0">Drop the model folder here, <b>choose the folder</b> or <a href="#" id="up-pickfiles">choose the files</a></div>' +
        '<input id="up-files" type="file" hidden webkitdirectory directory><input id="up-mfiles" type="file" hidden multiple accept=".json,.safetensors,.bin,.model,.txt,.jinja,.py,.tiktoken">' +
        '<div class="sub">A Hugging Face model folder: config.json, the .safetensors (or .bin) weight files, and the tokenizer files. A folder dialog shows folders only, so to see the .safetensors files use choose the files and select them all. Hidden files such as .cache stay behind.</div><div class="upsum" id="up-sum"></div><div id="up-check"></div></div>'
      : '<div class="srow"><label class="lbl">What you have</label><div class="chips" id="up-mode">' +
        chip("One set of files", true, 'data-upmode="one"') +
        chip("Separate train, validation and test", false, 'data-upmode="parts"') +
        "</div>" +
        '<div class="sub">Row files (JSONL, JSON, CSV, Parquet) or pictures in one folder per class, such as EuroSAT/AnnualCrop/*.jpg. Thousands of pictures go quickest as one .zip or .tar file, unpacked on the cluster. One set: files or folders named train, validation (or val, dev) and test are kept apart as they are, and the rest can be split for you. Separate: put each part in its own box.</div></div>' +
        '<div id="up-zones"></div>' +
        '<div class="srow" id="up-hold">' +
        switchHtml("up-holdon", false, "Split into training, validation and test") +
        '<div class="chips" id="up-holdpct" style="display:none;margin-top:8px"><input id="up-hval" type="number" min="0" max="49" step="0.5" value="2" style="width:80px"><span class="muted">% validation</span>' +
        '<input id="up-htest" type="number" min="0" max="49" step="0.5" value="2" style="width:80px;margin-left:12px"><span class="muted">% test</span></div>' +
        '<div class="sub">Only the parts the files do not have already are made, from the training rows, the same way every time. Works on row files and on pictures in class folders, split class by class; pictures are listed, not copied.</div></div>') +
      '<div class="srow"><label class="lbl req" for="up-name">Name</label><input id="up-name" type="text" maxlength="64" spellcheck="false" autocomplete="off"><div class="sub">' +
      (model
        ? "The folder is saved as models/&lt;name&gt; in your run folder."
        : "Saved as data/&lt;name&gt; in your run folder and kept as version 1 of this dataset.") +
      " Letters, digits, _ - and .</div></div>" +
      '<div class="srow"><label class="lbl" for="up-note">Note (optional)</label><textarea id="up-note" rows="2" maxlength="2000" style="width:100%"></textarea></div>' +
      '<div id="up-big"></div><div id="up-msg" class="sub" style="color:var(--bad)"></div>' +
      '<div class="dlg-act"><button class="btn" type="button" id="me-cancel">Cancel</button><button class="btn primary" type="button" id="up-go" disabled>Upload</button></div>',
  );
  $("#anabody").setAttribute("data-up", kind);
  UPS = { mode: "one", p: {} };
  if (!model) upZones();
  upShowPick(null);
  tipify($("#anabody"));
}
var UPS = { mode: "one", p: {} },
  UP_ZONES = {
    one: [["all", "Files", true]],
    parts: [
      ["train", "Training", true],
      ["val", "Validation", false],
      ["test", "Test", false],
    ],
  };
function upZones() {
  $("#up-zones").innerHTML = UP_ZONES[UPS.mode]
    .map(function (z) {
      var p = UPS.p[z[0]];
      return (
        '<div class="srow"><label class="lbl' +
        (z[2] ? " req" : "") +
        '">' +
        z[1] +
        (z[2] ? "" : ' <span class="muted">(optional)</span>') +
        '</label><div class="updrop" data-upz="' +
        z[0] +
        '" role="button" tabindex="0">' +
        (p
          ? "<b>" +
            p.files.length +
            (p.files.length === 1 ? " file" : " files") +
            "</b> · " +
            formatBytes(p.total) +
            ' · <a href="#" data-upclr="' +
            z[0] +
            '">clear</a>'
          : 'Drop files here, <b>choose files</b> or <a href="#" data-updir="' + z[0] + '">a folder</a>') +
        "</div>" +
        '<input type="file" hidden multiple data-upin="' +
        z[0] +
        '"><input type="file" hidden webkitdirectory directory data-upindir="' +
        z[0] +
        '"></div>'
      );
    })
    .join("");
  $("#up-hold").style.display = UPS.mode === "parts" ? "none" : ""; /* separate parts given: nothing to split */
}
function upMerged() {
  if (UPS.mode === "one") return UPS.p.all || null;
  if (!UPS.p.train) return null;
  var out = { files: [], skipped: [], bad: [], root: UPS.p.train.root, total: 0 },
    dir = { train: "train/", val: "validation/", test: "test/" };
  ["train", "val", "test"].forEach(function (k) {
    var p = UPS.p[k];
    if (!p) return;
    p.files.forEach(function (x) {
      out.files.push({ f: x.f, path: dir[k] + x.path, size: x.size });
    });
    out.skipped = out.skipped.concat(p.skipped);
    out.bad = out.bad.concat(p.bad);
    out.total += p.total;
  });
  return out;
}
function modelProblem(names) {
  /* the same checks as the cluster's (uploads.model_files_problem) */
  var top = names.filter(function (n) {
      return n.indexOf("/") < 0;
    }),
    low = top.map(function (n) {
      return n.toLowerCase();
    });
  var w = top.filter(function (n) {
    var l = n.toLowerCase();
    return /\.(safetensors|bin)$/.test(l) && l !== "training_args.bin";
  });
  if (low.indexOf("adapter_config.json") >= 0 && low.indexOf("config.json") < 0)
    return "This is a LoRA adapter (adapter_config.json), not a full model. Merge it into its base model first (Models, More, Save as full model), or upload the base model folder.";
  if (low.indexOf("config.json") < 0)
    return low.some(function (n) {
      return /\.gguf$/.test(n);
    })
      ? "GGUF files are for llama.cpp. ExaAI needs the Hugging Face folder with config.json and .safetensors files."
      : "config.json is missing. Choose the folder that holds it, or select config.json together with the weight files.";
  if (!w.length) return "No weight files. Select the .safetensors (or .bin) files together with config.json.";
  var sh = {};
  w.forEach(function (n) {
    var m = n.match(/^(.*)-(\d{5})-of-(\d{5})\.(safetensors|bin)$/);
    if (m) {
      var k = m[1] + "|" + m[3] + "|" + m[4];
      (sh[k] = sh[k] || {})[+m[2]] = 1;
    }
  });
  for (var k in sh) {
    var p = k.split("|"),
      t = +p[1],
      miss = [];
    for (var i = 1; i <= t; i++) if (!sh[k][i]) miss.push(i);
    if (miss.length)
      return (
        miss.length +
        " of " +
        t +
        " weight files are missing, for example " +
        p[0] +
        "-" +
        String(miss[0]).padStart(5, "0") +
        "-of-" +
        p[1] +
        "." +
        p[2] +
        ". Select every part."
      );
  }
  return "";
}
function modelCheck(pick) {
  var names = pick.files.map(function (x) {
      return x.path;
    }),
    top = names
      .filter(function (n) {
        return n.indexOf("/") < 0;
      })
      .map(function (n) {
        return n.toLowerCase();
      });
  var w = pick.files.filter(function (x) {
    return (
      x.path.indexOf("/") < 0 && /\.(safetensors|bin)$/i.test(x.path) && x.path.toLowerCase() !== "training_args.bin"
    );
  });
  var tok = top.some(function (n) {
    return /^(tokenizer\.json|tokenizer\.model|vocab\.json|tokenizer_config\.json)$/.test(n);
  });
  var row = function (ok, t) {
    return (
      '<li class="' +
      (ok === true ? "ok" : ok === false ? "no" : "warn") +
      '">' +
      (ok === true ? ic("check") : ok === false ? ic("close") : ic("help")) +
      "<span>" +
      t +
      "</span></li>"
    );
  };
  return {
    why: modelProblem(names),
    html:
      '<ul class="upchk">' +
      row(top.indexOf("config.json") >= 0, "config.json") +
      row(
        w.length > 0,
        w.length
          ? w.length +
              " weight file" +
              (w.length === 1 ? "" : "s") +
              " · " +
              formatBytes(
                w.reduce(function (a, x) {
                  return a + x.size;
                }, 0),
              ) +
              " · " +
              esc(
                w
                  .slice(0, 2)
                  .map(function (x) {
                    return x.path;
                  })
                  .join(", "),
              ) +
              (w.length > 2 ? " …" : "")
          : "weight files (.safetensors or .bin)",
      ) +
      row(
        tok ? true : "warn",
        tok
          ? "tokenizer files"
          : "no tokenizer files: chat and training need them, add tokenizer.json and tokenizer_config.json",
      ) +
      "</ul>",
  };
}
function upShowPick(pick) {
  var kind = $("#anabody").getAttribute("data-up");
  upShowPick.p = pick;
  var mc = kind === "model" && pick && pick.files.length ? modelCheck(pick) : null;
  if ($("#up-check"))
    $("#up-check").innerHTML = mc ? mc.html + (mc.why ? '<div class="upwhy">' + esc(mc.why) + "</div>" : "") : "";
  if ($("#up-sum"))
    $("#up-sum").textContent = pick
      ? pick.files.length +
        (pick.files.length === 1 ? " file" : " files") +
        " · " +
        formatBytes(pick.total) +
        (pick.skipped.length ? " · " + pick.skipped.length + " hidden left out" : "")
      : "";
  $("#up-msg").textContent =
    pick && pick.bad.length
      ? pick.bad.length +
        " file(s) have names that cannot be used, for example " +
        pick.bad[0] +
        ". Rename them with letters, digits, spaces and _ . - + ( ) = , @"
      : "";
  if (pick && !$("#up-name").value) $("#up-name").value = upName(pick.root);
  var wd = (state && state.workdir) || "<run folder>",
    big = pick && pick.total > UP_BIG;
  $("#up-big").innerHTML = big
    ? '<div class="upbig">This is ' +
      formatBytes(pick.total) +
      ". Through the browser that can take hours. rsync from a terminal on this computer is faster and goes on after a break:<code>rsync -avP --partial " +
      esc(pick.root || "FOLDER") +
      "/ " +
      esc((state && state.user) || "you") +
      "@&lt;login node&gt;:" +
      esc(
        wd.replace(/\/+$/, "") +
          (kind === "model" ? "/models/" : "/data/") +
          ($("#up-name").value || upName(pick.root)),
      ) +
      "/</code>Then use <b>Add a folder</b> to put it on this page. You can still upload here if you prefer.</div>"
    : "";
  $("#up-go").disabled = !(pick && pick.files.length && !pick.bad.length && !(mc && mc.why));
}
document.addEventListener("click", function (e) {
  if (e.target && e.target.id === "up-pickfiles") {
    e.preventDefault();
    e.stopPropagation();
    $("#up-mfiles").click();
    return;
  }
  if (e.target && e.target.closest && e.target.closest("#up-drop")) $("#up-files").click();
});
document.addEventListener("change", function (e) {
  if (e.target && e.target.id === "up-mfiles") upShowPick(upPick("model", e.target.files));
});
function upDropped(dt) {
  /* the files of a drop, with the paths inside a dropped folder */
  var items = dt && dt.items ? Array.prototype.slice.call(dt.items) : [],
    entries = items
      .map(function (i) {
        return i.webkitGetAsEntry && i.webkitGetAsEntry();
      })
      .filter(Boolean);
  if (!entries.length) return Promise.resolve(Array.prototype.slice.call((dt && dt.files) || []));
  var one = entries.length === 1 && entries[0].isDirectory,
    out = [];
  function walk(en) {
    if (en.isFile)
      return new Promise(function (ok) {
        en.file(
          function (f) {
            var p = en.fullPath.replace(/^\//, "");
            f._rel = one ? p.split("/").slice(1).join("/") : p;
            out.push(f);
            ok();
          },
          function () {
            ok();
          },
        );
      });
    var rd = en.createReader(),
      all = [];
    return new Promise(function (ok) {
      (function more() {
        rd.readEntries(
          function (es) {
            if (!es.length)
              return Promise.all(all.map(walk)).then(function () {
                ok();
              });
            all = all.concat(Array.prototype.slice.call(es));
            more();
          },
          function () {
            ok();
          },
        );
      })();
    });
  }
  return Promise.all(entries.map(walk)).then(function () {
    if (one) out.root = entries[0].name;
    return out;
  });
}
document.addEventListener("click", function (e) {
  var t = e.target;
  if (!t || !t.closest || !$("#up-zones") || !t.closest("#anabody")) return;
  var m = t.closest("[data-upmode]");
  if (m) {
    UPS.mode = m.getAttribute("data-upmode");
    UPS.p = {};
    $("#up-mode")
      .querySelectorAll("[data-upmode]")
      .forEach(function (c) {
        c.classList.toggle("on", c === m);
        c.setAttribute("aria-pressed", c === m ? "true" : "false");
      });
    upZones();
    upShowPick(null);
    return;
  }
  var c = t.closest("[data-upclr]");
  if (c) {
    e.preventDefault();
    e.stopPropagation();
    delete UPS.p[c.getAttribute("data-upclr")];
    upZones();
    upShowPick(upMerged());
    return;
  }
  var d = t.closest("[data-updir]");
  if (d) {
    e.preventDefault();
    e.stopPropagation();
    $('[data-upindir="' + d.getAttribute("data-updir") + '"]').click();
    return;
  }
  var z = t.closest("[data-upz]");
  if (z) $('[data-upin="' + z.getAttribute("data-upz") + '"]').click();
  if (t.id === "up-holdon") $("#up-holdpct").style.display = t.checked ? "" : "none";
});
document.addEventListener("change", function (e) {
  var t = e.target,
    k = t && t.getAttribute && (t.getAttribute("data-upin") || t.getAttribute("data-upindir"));
  if (!k) return;
  if (t.files && t.files.length) {
    UPS.p[k] = upPick("data", t.files);
  }
  upZones();
  upShowPick(upMerged());
});
document.addEventListener("keydown", function (e) {
  if (e.target && e.target.id === "up-drop" && (e.key === "Enter" || e.key === " ")) {
    e.preventDefault();
    $("#up-files").click();
  }
});
document.addEventListener("change", function (e) {
  if (e.target && e.target.id === "up-files") upShowPick(upPick($("#anabody").getAttribute("data-up"), e.target.files));
});
document.addEventListener("input", function (e) {
  if (e.target && e.target.id === "up-name" && upShowPick.p) upShowPick(upShowPick.p);
});
["dragover", "dragleave", "drop"].forEach(function (ev) {
  document.addEventListener(ev, function (e) {
    var z = e.target && e.target.closest && e.target.closest("#up-drop,[data-upz]");
    if (!z) return;
    e.preventDefault();
    if (z.hasAttribute("data-upz")) {
      z.classList.toggle("over", ev === "dragover");
      if (ev === "drop" && e.dataTransfer) {
        var zk = z.getAttribute("data-upz");
        upDropped(e.dataTransfer).then(function (fs) {
          UPS.p[zk] = upPick("data", fs);
          upZones();
          upShowPick(upMerged());
        });
      }
      return;
    }
    z.classList.toggle("over", ev === "dragover");
    if (ev === "drop" && e.dataTransfer) {
      var kd = $("#anabody").getAttribute("data-up");
      upDropped(e.dataTransfer).then(function (fs) {
        upShowPick(upPick(kd, fs));
      });
    }
  });
});
document.addEventListener("click", function (e) {
  if (!e.target || e.target.id !== "up-go") return;
  var kind = $("#anabody").getAttribute("data-up"),
    pick = upShowPick.p,
    name = $("#up-name").value.trim(),
    note = $("#up-note").value;
  var hold =
    kind === "data" && $("#up-holdon") && $("#up-holdon").checked && $("#up-hold").style.display !== "none"
      ? { hold_val: $("#up-hval").value, hold_test: $("#up-htest").value }
      : null;
  if (!pick || !pick.files.length) return;
  e.target.disabled = true;
  $("#up-msg").textContent = "";
  postLaunch({
    kind: "upload",
    action: "begin",
    what: kind,
    name: name,
    note: note,
    files: pick.files.map(function (x) {
      return { path: x.path, size: x.size };
    }),
  })
    .then(function (r) {
      if (!(r.j && r.j.ok)) {
        $("#up-msg").textContent = (r.j && r.j.error) || "The upload could not start.";
        e.target.disabled = false;
        return;
      }
      $("#anabox").close();
      UP = {
        id: r.j.id,
        kind: kind,
        name: name,
        hold: hold,
        files: pick.files,
        i: 0,
        off: 0,
        total: pick.total,
        sent: 0,
        chunk: Math.min(8 * 2 ** 20, r.j.chunk || 8 * 2 ** 20),
        tries: 0,
        t0: Date.now(),
        over: false,
        err: "",
        ctl: null,
      };
      upTray();
      upNext();
    })
    .catch(function () {
      $("#up-msg").textContent = "The page could not reach the hub.";
      e.target.disabled = false;
    });
});
function ownTestPicks() {
  /* datasets with a test part: one click fills in the test data */
  var ds = ((pathOpts && pathOpts.datasets) || [])
    .map(function (d) {
      return { name: d.name, v: d.versions[0] };
    })
    .filter(function (x) {
      return x.v && x.v.parts && x.v.parts.test;
    });
  if (!ds.length)
    return '<div class="sub" style="margin-top:6px">No dataset has a test part yet: split one under Datasets, More, Split data, or give a test file below.</div>';
  return (
    '<div class="chips" style="margin-top:8px">' +
    ds
      .map(function (x) {
        var p = x.v.parts.test;
        return chip(
          x.name + " v" + x.v.version + " · test",
          launchForm.own.data === p,
          'data-owntest="' +
            esc(p) +
            '" data-ownname="' +
            esc(
              (x.name + "_test")
                .replace(/[^A-Za-z0-9_]+/g, "_")
                .replace(/^[^A-Za-z]+/, "t_")
                .slice(0, 60),
            ) +
            '"',
        );
      })
      .join("") +
    "</div>"
  );
}
function partsLine(p) {
  if (!p) return "";
  var n = { train: "train", val: "validation", test: "test" },
    R = p.rows || {},
    rk = { train: "train", val: "validation", test: "test" };
  return ["train", "val", "test"]
    .filter(function (k) {
      return p[k];
    })
    .map(function (k) {
      return n[k] + (R[rk[k]] != null ? " " + Number(R[rk[k]]).toLocaleString() : "");
    })
    .join(" / ");
}
function partsText(p) {
  var n = { train: "training", val: "validation", test: "test" },
    k = ["train", "val", "test"].filter(function (x) {
      return p && p[x];
    });
  return (
    k
      .map(function (x) {
        return n[x];
      })
      .join(", ") + " parts"
  );
}
function upDoneBytes() {
  var n = 0;
  for (var k = 0; k < UP.i; k++) n += UP.files[k].size;
  return n + UP.off;
}
function upNext() {
  if (!UP || UP.over) return;
  while (UP.i < UP.files.length && UP.off >= UP.files[UP.i].size) {
    UP.i++;
    UP.off = 0;
  }
  if (UP.i >= UP.files.length) return upFinish();
  var f = UP.files[UP.i],
    end = Math.min(f.size, UP.off + UP.chunk),
    part = f.f.slice(UP.off, end);
  UP.ctl = window.AbortController ? new AbortController() : null;
  fetch("api/upload?id=" + UP.id + "&file=" + UP.i + "&offset=" + UP.off, {
    method: "POST",
    headers: { "X-Requested-With": "bhaskera", "Content-Type": "application/octet-stream" },
    body: part,
    signal: UP.ctl ? UP.ctl.signal : undefined,
    credentials: "same-origin",
  })
    .then(function (res) {
      return res
        .json()
        .catch(function () {
          return {};
        })
        .then(function (j) {
          return { s: res.status, j: j };
        });
    })
    .then(function (r) {
      if (!UP || UP.over) return;
      if (r.s === 200) {
        UP.off = r.j.have;
        UP.tries = 0;
        UP.note = "";
        upTray();
        return upNext();
      }
      if (r.s === 409 && r.j.have != null) {
        UP.off = r.j.have;
        return upNext();
      } // the cluster already has more of this file: go on from there
      if (r.s === 413 && UP.chunk > 256 * 1024) {
        UP.chunk = Math.max(256 * 1024, Math.floor(UP.chunk / 2));
        return upNext();
      } // a proxy on the way allows only smaller pieces
      if (r.s === 400 || r.s === 403 || r.s === 404 || r.s === 507)
        return upFail(r.j.error || "The cluster refused the upload.");
      upRetry(r.j.error || "The cluster did not answer.");
    })
    .catch(function () {
      if (UP && !UP.over) upRetry("The connection was lost.");
    });
}
function upRetry(why) {
  UP.tries++;
  if (UP.tries > 8) {
    UP.note = "";
    return upFail("Paused: the cluster cannot be reached right now. Press Retry to go on from where it stopped.", true);
  }
  var wait = Math.min(30, Math.pow(2, UP.tries - 1));
  UP.note = "Reconnecting …";
  upTray();
  clearTimeout(UP.timer);
  UP.timer = setTimeout(function () {
    UP.note = "";
    upNext();
  }, wait * 1000);
}
function upFail(msg, canRetry) {
  UP.err = msg;
  UP.paused = !!canRetry;
  if (!canRetry) UP.over = true;
  upTray();
}
function upFinish() {
  UP.err = "";
  UP.finishing = true;
  upTray();
  postLaunch(Object.assign({ kind: "upload", action: "finish", id: UP.id }, UP.hold || {}))
    .then(function (r) {
      if (!(r.j && r.j.ok)) return upFail((r.j && r.j.error) || "The files arrived but could not be saved.");
      UP.over = true;
      UP.done = true;
      upTray();
      if (r.j.kind === "model") toast("Uploaded " + UP.name + ". It is on the Models page.", { check: true });
      else {
        UP.note = r.j.warning || (r.j.parts ? partsText(r.j.parts) : "Done");
        upTray();
      } /* a dataset: the tick in the upload box says it, no message on top */
      if (r.j.kind === "data") watchTask();
      loadModels();
      setTimeout(function () {
        if (UP && UP.done) {
          UP = null;
          upTray();
        }
      }, 8000);
    })
    .catch(function () {
      upRetryFinish();
    });
}
function upRetryFinish() {
  UP.tries++;
  if (UP.tries > 8) return upFail("The files arrived but the page lost the hub. Press Retry.", true);
  setTimeout(upFinish, 2000 * UP.tries);
}
function upCancel() {
  if (!UP) return;
  var id = UP.id;
  UP.over = true;
  clearTimeout(UP.timer);
  if (UP.ctl)
    try {
      UP.ctl.abort();
    } catch (e) {}
  UP = null;
  upTray();
  postLaunch({ kind: "upload", action: "cancel", id: id }).catch(function () {});
  toast("Upload cancelled. Nothing was kept.");
}
function upProgress() {
  /* how far the upload is: percent and one line of bytes, speed and time left (the box and the table row share it) */
  var done = UP.done ? UP.total : upDoneBytes(),
    pct = UP.total ? Math.min(100, Math.floor((100 * done) / UP.total)) : 100,
    secs = (Date.now() - UP.t0) / 1000,
    rate = secs > 2 ? done / secs : 0;
  var left = rate > 0 && !UP.done ? Math.round((UP.total - done) / rate) : null;
  var line = UP.done
    ? "Done"
    : UP.finishing && !UP.err
      ? "Saving …"
      : formatBytes(done) +
        " of " +
        formatBytes(UP.total) +
        (rate ? " · " + formatBytes(rate) + "/s" : "") +
        (left != null && left > 0
          ? " · about " +
            (left >= 3600
              ? Math.round(left / 3600) + " h"
              : left >= 60
                ? Math.round(left / 60) + " min"
                : left + " s") +
            " left"
          : "");
  return { pct: pct, line: UP.err || UP.note || line };
}
function upTray() {
  var t = $("#uptray");
  upRows();
  if (!UP) {
    if (t) t.remove();
    return;
  }
  if (!t) {
    t = document.createElement("div");
    t.id = "uptray";
    t.setAttribute("role", "status");
    document.body.appendChild(t);
  }
  var pr = upProgress(),
    pct = pr.pct;
  t.classList.toggle("done", !!UP.done);
  t.innerHTML =
    '<div class="r"><b>' +
    (UP.done
      ? '<svg class="tcheck" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="10"/><path d="M7.2 12.4l3.2 3.2 6.4-6.6"/></svg> Uploaded '
      : ic("up") + " Uploading ") +
    esc(UP.name) +
    "</b><span>" +
    pct +
    '%</span></div><div class="bar"><i style="width:' +
    pct +
    '%"></i></div>' +
    '<div class="' +
    (UP.err ? "err" : "m") +
    '">' +
    esc(pr.line) +
    "</div>" +
    (UP.done
      ? ""
      : '<div class="acts">' +
        (UP.paused ? '<button class="btn small" type="button" id="up-retry">Retry</button>' : "") +
        (UP.over && !UP.paused
          ? '<button class="btn small" type="button" id="up-close">Close</button>'
          : '<button class="btn small" type="button" id="up-cancel">Cancel</button>') +
        "</div>");
}
function upBar(pct) {
  return (
    '<span class="dlcell"><span class="dlspin" aria-hidden="true"></span><span class="dlbar sm"><i style="width:' +
    pct +
    '%"></i></span><span class="dlpct">' +
    pct +
    "%</span></span>"
  );
}
function upRowAction() {
  if (UP.paused) return '<button class="btn small" type="button" data-upact="retry">Retry</button>';
  if (UP.over) return "";
  return '<button class="btn small" type="button" data-upact="cancel">Cancel</button>';
}
function upDataRow(pr) {
  /* the upload as a row on top of the Datasets table, as a download is shown */
  return (
    '<tr class="dlrowt"><td><b>' +
    esc(UP.name) +
    '</b></td><td class="muted">' +
    (UP.done ? "Uploaded" : "Uploading") +
    "</td><td>" +
    upBar(pr.pct) +
    ' <span class="muted" style="margin-left:8px">' +
    esc(pr.line) +
    '</span></td><td class="muted">From this computer</td><td><div class="runact">' +
    upRowAction() +
    "</div></td></tr>"
  );
}
function upModelRow(pr) {
  /* the upload as a row on top of the Models table: name, state, source, size, progress, action */
  return (
    '<tr class="dlrowt"><td><b>' +
    esc(UP.name) +
    '</b></td><td class="muted">' +
    (UP.done ? "Uploaded" : "Uploading") +
    '</td><td class="muted">From this computer</td><td></td><td class="num muted">' +
    formatBytes(UP.total) +
    '</td><td style="padding-left:24px" title="' +
    esc(pr.line) +
    '">' +
    upBar(pr.pct) +
    '</td><td></td><td><div class="runact">' +
    upRowAction() +
    "</div></td></tr>"
  );
}
function upRows() {
  /* fill the upload row of the Datasets and Models tables, or empty them when nothing is uploading */
  var dataBody = $("#dataup"),
    modelBody = $("#modelup");
  var pr = UP ? upProgress() : null;
  if (dataBody) dataBody.innerHTML = UP && UP.kind === "data" ? upDataRow(pr) : "";
  if (modelBody) modelBody.innerHTML = UP && UP.kind === "model" ? upModelRow(pr) : "";
}
document.addEventListener("click", function (e) {
  var act = e.target && e.target.getAttribute ? e.target.getAttribute("data-upact") : "",
    id = act ? "up-" + act : e.target && e.target.id; /* the table row's buttons do what the box's do */
  if (id === "up-cancel") upCancel();
  else if (id === "up-retry" && UP) {
    UP.paused = false;
    UP.tries = 0;
    UP.err = "";
    upTray();
    if (UP.finishing) upFinish();
    else upNext();
  } else if (id === "up-close") {
    var x = UP;
    UP = null;
    upTray();
    if (x && !x.done) postLaunch({ kind: "upload", action: "cancel", id: x.id }).catch(function () {});
  }
});
window.addEventListener("beforeunload", function (e) {
  if (UP && !UP.over) {
    e.preventDefault();
    e.returnValue = "";
  }
});
function addModelDir() {
  var rm = (pathOpts && pathOpts.model_removed) || [];
  openAna(
    "Add a model folder",
    '<div class="srow"><label class="lbl req" for="ma-path">Folder</label><input id="ma-path" type="text" data-path="dir" spellcheck="false" autocomplete="off" placeholder="/scratch/…/models/Qwen3-8B"><div class="sub">The folder that holds config.json and the weight files (.safetensors or .bin). The files stay where they are.</div></div>' +
      '<div class="srow"><label class="lbl" for="ma-name">Name (optional)</label><input id="ma-name" type="text" maxlength="64"><div class="sub">Shown on the Models page. Leave empty to use the folder name.</div></div>' +
      '<div class="srow"><label class="lbl" for="ma-note">Note (optional)</label><textarea id="ma-note" rows="3" maxlength="2000" style="width:100%"></textarea></div>' +
      (rm.length
        ? '<div class="srow"><label class="lbl">Removed earlier</label><div class="chips" style="display:flex;flex-wrap:wrap;gap:6px">' +
          rm
            .map(function (m) {
              return (
                '<button class="btn small" type="button" data-ma-back="' +
                esc(m.path) +
                '" title="' +
                esc(m.path) +
                '">' +
                esc(m.name) +
                "</button>"
              );
            })
            .join("") +
          '</div><div class="sub">Click one to put it back on the list.</div></div>'
        : "") +
      '<div id="ma-msg" class="sub" style="color:var(--bad)"></div><div class="dlg-act"><button class="btn" type="button" id="me-cancel">Cancel</button><button class="btn primary" type="button" id="ma-go">Add</button></div>',
  );
  tipify($("#anabody"));
}
function sendModelAdd(path, name, note) {
  postLaunch({ kind: "modeldir", action: "add", path: path, name: name || "", note: note || "" })
    .then(function (r) {
      if (r.j && r.j.ok) {
        $("#anabox").close();
        toast("Added " + r.j.name + " to Models.");
        loadModels();
      } else $("#ma-msg").textContent = (r.j && r.j.error) || "Could not add that folder.";
    })
    .catch(function () {
      $("#ma-msg").textContent = "The page could not reach the hub.";
    });
}
function editModelDir(path) {
  var m = ((pathOpts && pathOpts.model_dirs) || []).filter(function (x) {
    return x.path === path;
  })[0];
  if (!m) return;
  sideOpen({
    key: "mdir|" + path,
    sub: "Edit model folder",
    title: m.name,
    editing: true,
    html:
      '<div class="pedit"><div class="srow"><label class="lbl req" for="me-name">Name</label><input id="me-name" type="text" maxlength="64" value="' +
      esc(m.name) +
      '"><div class="sub">The name shown on this page. The folder on disk keeps its name (' +
      esc(m.folder || "") +
      ").</div></div>" +
      '<div class="srow"><label class="lbl" for="me-note">Note</label><textarea id="me-note" rows="5" maxlength="2000" style="width:100%">' +
      esc(m.note || "") +
      "</textarea></div>" +
      '<div id="me-msg" class="sub" style="color:var(--bad)"></div></div>',
    actions: [
      xb("", 'id="me-save" data-p="' + esc(path) + '"', "Save"),
      xb("x2", 'id="me-pcancel" data-p="' + esc(path) + '"', "Cancel"),
    ],
  });
  tipify($("#rpbody"));
  var i = $("#me-name");
  if (i) i.focus();
}
document.addEventListener("click", function (e) {
  var t = e.target.closest && e.target.closest("#me-pcancel");
  if (t) modelDetails(t.getAttribute("data-p"));
});
document.addEventListener("click", function (e) {
  var t = e.target,
    b = t.closest && t.closest("[data-md]");
  if (t.id === "me-cancel") {
    $("#anabox").close();
    return;
  }
  if (t.id === "me-save") {
    var mp = t.getAttribute("data-p");
    postLaunch({ kind: "modeldir", action: "edit", path: mp, name: $("#me-name").value, note: $("#me-note").value })
      .then(function (r) {
        if (r.j && r.j.ok) {
          toast("Saved.");
          if (RS) RS.editing = false;
          loadModels().then(function () {
            modelDetails(mp);
          });
        } else $("#me-msg").textContent = (r.j && r.j.error) || "Could not save that.";
      })
      .catch(function () {
        $("#me-msg").textContent = "The page could not reach the hub.";
      });
    return;
  }
  if (t.id === "ma-go") {
    sendModelAdd($("#ma-path").value.trim(), $("#ma-name").value, $("#ma-note").value);
    return;
  }
  if (t.getAttribute && t.getAttribute("data-ma-back")) {
    sendModelAdd(t.getAttribute("data-ma-back"));
    return;
  }
  if (t.id === "md-del") {
    var dp = $("#anabody").getAttribute("data-mpath");
    postLaunch({ kind: "modeldir", action: "delete", path: dp, confirm: $("#md-confirm").value.trim() })
      .then(function (r) {
        if (r.j && r.j.ok) {
          $("#anabox").close();
          toast("Deleted " + dp + ".");
          loadModels();
        } else $("#md-msg").textContent = (r.j && r.j.error) || "Could not delete it.";
      })
      .catch(function () {
        $("#md-msg").textContent = "The page could not reach the hub.";
      });
    return;
  }
  if (!b) return;
  var p = b.getAttribute("data-p"),
    md = b.getAttribute("data-md");
  if (md === "edit") {
    closeRowMenus();
    editModelDir(p);
    return;
  }
  if (md === "details") {
    closeRowMenus();
    modelDetails(p);
    return;
  }
  if (md === "delete") {
    closeRowMenus();
    var dm = ((pathOpts && pathOpts.model_dirs) || []).filter(function (x) {
        return x.path === p;
      })[0],
      fname = p.split("/").filter(Boolean).pop();
    openAna(
      "Delete files of " + (dm ? dm.name : fname),
      '<div style="margin-bottom:10px">This deletes <span class="mono">' +
        esc(p) +
        "</span>" +
        (dm ? " (" + formatBytes(dm.bytes) + ")" : "") +
        " from disk. It cannot be undone. Jobs and recipes that use this folder will stop working.</div>" +
        '<div class="srow"><label class="lbl req" for="md-confirm">Type <b>' +
        esc(fname) +
        '</b> to confirm</label><input id="md-confirm" type="text" autocomplete="off" spellcheck="false"></div>' +
        '<div id="md-msg" class="sub" style="color:var(--bad)"></div><div class="dlg-act"><button class="btn" type="button" id="me-cancel">Cancel</button><button class="btn danger" type="button" id="md-del">Delete files</button></div>',
    );
    $("#anabody").setAttribute("data-mpath", p);
    return;
  }
  if (b.getAttribute("data-sure") !== "1") {
    b.setAttribute("data-sure", "1");
    b.textContent = "Sure? Remove";
    setTimeout(function () {
      b.removeAttribute("data-sure");
      b.textContent = "Remove";
    }, 4000);
    return;
  }
  postLaunch({ kind: "modeldir", action: "remove", path: p }).then(function (r) {
    closeRowMenus();
    toast(
      r.j && r.j.ok
        ? "Removed from the list. The files were not touched."
        : (r.j && r.j.error) || "Could not remove that.",
    );
    loadModels();
  });
});
function renderModels() {
  /* one list of every model: fine-tuned (registered from a run), full models, downloaded and added folders; the tabs pick a kind */
  var dl = TASKS.filter(function (t) {
      return t.kind === "download" && t.what === "model" && (live(t) || t.state === "failed");
    }),
    busy = {};
  dl.forEach(function (t) {
    if (t.target && live(t)) busy[t.target] = 1;
  });
  var all = [];
  (regModels || []).forEach(function (m) {
    (m.refs || []).forEach(function (v) {
      var r = findRun(v.run_id);
      all.push({
        kind: "finetuned",
        run: v.run_id,
        side: "model|" + m.name + "|" + v.version,
        name: m.name,
        note: v.note,
        t: Number(v.created || 0) / 1000 || (r && r.started) || 0,
        type: "Fine-tuned",
        from: v.run_name || v.base_model || String(v.run_id || "").slice(0, 8),
        fromTitle: (v.base_model ? "Base model " + v.base_model + " · " : "") + "Run " + (v.run_name || v.run_id),
        ver:
          "v" +
          esc(v.version) +
          ((v.aliases || []).length
            ? " " +
              (v.aliases || [])
                .map(function (a) {
                  return '<span class="chip">' + esc(a) + "</span>";
                })
                .join(" ")
            : ""),
        size: null,
        loss: v.eval_loss != null && v.eval_loss !== "" ? Number(v.eval_loss) : r && r.eval_loss,
        text: [m.name, "v" + v.version, v.run_name, v.run_id, v.base_model, (v.aliases || []).join(" "), v.note].join(
          " ",
        ),
      });
    });
  });
  ((pathOpts && pathOpts.model_dirs) || []).concat((pathOpts && pathOpts.shared_models) || []).forEach(function (m) {
    if (busy[m.path]) return;
    var k = mkind(m);
    var from =
      m.source === "merged"
        ? m.base || ""
        : m.source === "huggingface"
          ? m.repo || ""
          : m.source === "shared"
            ? "Shared on this cluster"
            : m.path.split("/").slice(-2).join("/");
    all.push({
      kind: k[0],
      path: m.path,
      side: "mdir|" + m.path,
      name: m.name,
      note: m.note,
      t: m.date || 0,
      type: k[1],
      from: from,
      fromTitle: m.path,
      ver: '<span class="muted">–</span>',
      size: m.bytes,
      loss: null,
      text: [m.name, m.folder, m.path, m.repo, m.base, m.note, k[1]].join(" "),
    });
  });
  var counts = { all: all.length };
  all.forEach(function (x) {
    counts[x.kind] = (counts[x.kind] || 0) + 1;
  });
  rfTabs("m", counts);
  var rows = all
    .filter(function (x) {
      return rfHit("m", x.text, x.kind, x.kind);
    })
    .sort(function (a, b) {
      return (b.t || 0) - (a.t || 0);
    });
  var showDl = RF.m.tab === "all" || RF.m.tab === "downloaded";
  $("#modcount").textContent = all.length;
  $("#modeldl").innerHTML = showDl
    ? dl
        .map(function (t) {
          if (t.state === "failed")
            /* stays, with the reason, until it is tried again or dismissed (the buttons are handled in models.js) */
            return (
              '<tr class="dlrowt"><td><b>' +
              esc(
                String(t.repo || "")
                  .split("/")
                  .pop(),
              ) +
              '</b></td><td class="ell" colspan="4" title="' +
              esc(t.message || "") +
              '"><span style="color:var(--bad)">Did not finish: ' +
              esc(t.message || "the download stopped") +
              '</span></td><td colspan="2"><div class="runact"><button class="btn small" data-dl-retry="' +
              esc(t.id) +
              '" type="button">Retry</button><button class="btn small" data-dl-dismiss="' +
              esc(t.id) +
              '" type="button">Dismiss</button></div></td></tr>'
            );
          var pr = t.total ? Math.min(100, Math.round((100 * (t.done || 0)) / t.total)) : null,
            repo = String(t.repo || ""),
            size = t.total ? formatBytes(Math.min(t.done || 0, t.total)) + " of " + formatBytes(t.total) : "";
          return (
            '<tr class="dlrowt" title="' +
            esc(t.message || "Downloading") +
            '"><td><b>' +
            esc(repo.split("/").pop()) +
            '</b></td><td class="muted">Downloading</td><td class="muted ell" title="' +
            esc(repo) +
            '">' +
            esc(repo) +
            '</td><td><button class="btn small" data-dl-cancel="' +
            esc(t.id) +
            '" type="button">Cancel</button></td>' +
            '<td class="num muted">' +
            (t.total ? formatBytes(t.total) : "") +
            '</td><td style="padding-left:24px" title="' +
            esc(size) +
            '"><span class="dlcell"><span class="dlspin" aria-hidden="true"></span><span class="dlbar sm"><i style="width:' +
            (pr == null ? 4 : pr) +
            '%"></i></span><span class="dlpct">' +
            (pr == null ? "…" : pr + "%") +
            "</span></span></td><td></td></tr>"
          );
        })
        .join("")
    : "";
  var page = pageOf("mt", rows);
  $("#models").innerHTML = rows.length
    ? page
        .map(function (x) {
          return (
            '<tr data-side="' +
            esc(x.side) +
            '"><td><b>' +
            esc(x.name) +
            "</b>" +
            noteIc(x.note) +
            "</td><td>" +
            esc(x.type) +
            '</td><td class="muted ell" title="' +
            esc(x.fromTitle || x.from) +
            '">' +
            esc(x.from || "–") +
            "</td><td>" +
            x.ver +
            "</td>" +
            '<td class="num">' +
            (x.size != null ? formatBytes(x.size) : '<span class="muted">–</span>') +
            '</td><td class="muted" style="padding-left:24px">' +
            (x.t ? ago(x.t) : "–") +
            '</td><td class="num">' +
            (x.loss != null && !isNaN(x.loss) ? formatNumber(x.loss, 3) : '<span class="muted">–</span>') +
            '</td><td class="dact">' +
            rowActs(
              [riaBtn("eye", "Open details", 'data-ropen="1"')].concat(
                x.run
                  ? [
                      riaBtn("chat", "Chat with it", 'data-start="serve" data-run="' + esc(x.run) + '"'),
                      riaBtn("eval", "Benchmark it", 'data-start="eval" data-run="' + esc(x.run) + '"'),
                    ]
                  : x.path
                    ? [
                        riaBtn("deploy", "Start inference", 'data-dep-path="' + esc(x.path) + '"'),
                        riaBtn("down", "Download to this computer", 'data-mdown="' + esc(x.path) + '"'),
                      ]
                    : [],
              ),
              "",
              [],
            ) +
            "</td></tr>"
          );
        })
        .join("")
    : showDl && dl.length
      ? ""
      : regModels === null && !pathOpts
        ? '<tr><td colspan="8" class="muted" style="text-align:center;padding:22px">Loading …</td></tr>'
        : all.length
          ? emptyRow(8, "No models match", "Clear the filter to see all of them.")
          : emptyRow(8, "No models yet", "Register a finished run, download a model, or add a folder.");
  sideMark();
}
