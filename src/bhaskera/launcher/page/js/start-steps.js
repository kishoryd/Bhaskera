/* Prepare data writes recipes/tokenize-<name>.yaml and never over an existing one: say so beside the name, only when it is taken. */
function pnameTaken(n) {
  return (
    !!n &&
    ((launchForm.opts || {}).recipes || []).some(function (x) {
      return x.file === "tokenize-" + n + ".yaml";
    })
  );
}
function pnameWarn(n) {
  return pnameTaken(n) ? n + " is already used. Pick another name." : "";
}
function prepareData() {
  if (launchForm.prepBusy) return;
  if (blockMissing()) return;
  if (launchForm.rc.prepOnly && pnameTaken(launchForm.rc.pname)) {
    var pi = $("#f-rpname");
    if (pi) pi.focus();
    return;
  }
  launchForm.prepBusy = true;
  var r = launchForm.rc,
    f = {
      action: "start",
      kind: "tokenize",
      name: (r.prepOnly && r.pname) || r.name,
      model: r.model,
      train_path: r.raw.train,
      val_path: r.raw.val,
      format: r.raw.format,
      seq_len: r.raw.seq,
      model_kind: r.kind,
    };
  if (r.kind === "multimodal") {
    f.modalities = r.mods;
    f.media_root = r.raw.media;
  }
  showResult("", "Submitting the tokenization job …", "");
  api("api/launch", {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Requested-With": "bhaskera" },
    body: JSON.stringify(f),
  })
    .then(function (x) {
      if (x.j.error) {
        showResult("bad", "Not started", x.j.error);
        return;
      }
      if (x.j.ok) {
        (launchForm.flow = launchForm.flow || {}).data = x.j.job;
        refresh();
        $("#startout").hidden = true;
        doneTick(
          $("#startgo"),
          "Tokenization job #" + x.j.job + " started",
        ); /* a ticked circle on the button says it, no message */
        setTimeout(function () {
          if (!$("#startbox").open) return;
          if (!launchForm.flowOn) {
            $("#startbox").close();
            return;
          }
          launchForm.rc.prepOnly = false;
          launchForm.kind = "recipe";
          renderStart();
          var bd = $("#startbox .dlgbody");
          if (bd) bd.scrollTop = 0;
        }, 1300);
      } else showResult("bad", "Not submitted", x.j.output);
    })
    .catch(function () {
      showResult("bad", "Not started", "The page could not reach the hub.");
    })
    .then(function () {
      launchForm.prepBusy = false;
    });
}
/* Moving from one form to another inside the open dialog (New recipe -> Train, Train -> New recipe) keeps a trail, so Back
   returns to the form before with what was typed in it. */
/* Training is three forms in a row: prepare the data, write the recipe, start it. The bar on top shows where you are and
   moves between them both ways; every choice made on a step stays when you come back to it. */
function flowStep() {
  var k = launchForm.kind;
  if (!launchForm.flowOn) return "";
  return k === "train" ? "train" : k === "recipe" ? (launchForm.rc.prepOnly ? "data" : "recipe") : "";
}
function renderSteps() {
  var bar = $("#startsteps"),
    cur = flowStep(),
    r = launchForm.rc,
    fl = launchForm.flow || (launchForm.flow = {});
  bar.hidden = !cur;
  if (!cur) {
    return;
  }
  $("#startback").hidden = true;
  var done = {
    data: !!(fl.data || r.train || r.trainPath),
    recipe: !!(fl.recipe || (cur === "train" && launchForm.recipe)),
    train: false,
  };
  var say = {
    data: fl.data ? "Job #" + fl.data + " submitted" : r.train ? "Data chosen" : "Skip if your data is ready",
    recipe: fl.recipe ? fl.recipe : r.name ? r.name : "Model, data and settings",
    train: launchForm.recipe && cur === "train" ? "Nodes and time" : "Nodes and time",
  };
  var names = { data: "Tokenize data", recipe: "Create recipe", train: "Train" };
  bar.innerHTML = ["data", "recipe", "train"]
    .map(function (st, i) {
      var on = st === cur,
        ok = done[st] && !on;
      var ic =
        '<span class="sn" aria-hidden="true">' +
        (ok ? '<svg viewBox="0 0 16 16"><path d="M3.8 8.4l2.8 2.8 5.6-6"/></svg>' : i + 1) +
        "</span>";
      return (
        '<li class="' +
        (on ? "on" : ok ? "done" : "") +
        '"><button type="button" data-step="' +
        st +
        '"' +
        (on ? ' aria-current="step"' : "") +
        ' aria-label="Step ' +
        (i + 1) +
        ": " +
        names[st] +
        (ok ? ", done" : "") +
        '">' +
        ic +
        '<span style="min-width:0"><span class="sl">' +
        names[st] +
        "</span><small>" +
        esc(say[st]) +
        "</small></span></button></li>"
      );
    })
    .join("");
}
$("#startsteps").addEventListener("click", function (e) {
  var b = e.target.closest("[data-step]");
  if (!b) return;
  var st = b.getAttribute("data-step");
  if (st === flowStep()) return;
  if (st === "train") {
    launchForm.kind = "train";
  } else {
    launchForm.kind = "recipe";
    launchForm.rc.prepOnly = st === "data";
  }
  launchForm.step = 0;
  launchForm.trail = [];
  renderStart();
  var body = $("#startbox .dlgbody");
  if (body) body.scrollTop = 0;
});
function startGo(kind, quiet) {
  if ($("#startbox").open && kind && kind !== launchForm.kind) {
    (launchForm.trail = launchForm.trail || []).push(launchForm.kind);
  }
  launchForm.kind = kind;
  $("#startback").hidden = !(launchForm.trail && launchForm.trail.length);
}
$("#startfields").addEventListener("change", function (e) {
  if (e.target.id !== "f-ttogg") return; /* Split data: the test part is a switch */
  var tt = launchForm.tl;
  ["val", "seed", "name"].forEach(function (k) {
    var x = $("#f-t" + k);
    if (x) tt[k] = x.value;
  });
  if (e.target.checked) tt.test = tt.testWas || 2;
  else {
    tt.testWas = val("f-ttest") || 2;
    tt.test = 0;
  }
  renderStart();
  var sw = $("#f-ttogg");
  if (sw) sw.focus();
});
$("#startback").addEventListener("click", function () {
  var t = launchForm.trail || [];
  if (!t.length) return;
  launchForm.kind = t.pop();
  launchForm.step = 0;
  this.hidden = !t.length;
  renderStart();
});
$("#startbox").addEventListener("close", function () {
  launchForm.trail = [];
  launchForm.flow = {};
  $("#startback").hidden = true;
});
document.addEventListener("click", function (e) {
  var b = e.target.closest && e.target.closest("#f-newrecipe");
  if (!b) return;
  startGo("recipe");
  launchForm.step = 0;
  renderStart();
});
function openStart(kind, run) {
  if (!$("#startbox").open) {
    launchForm.part = "";
    launchForm.nodelist = "";
    NP.open = false;
    launchForm.trail = [];
    launchForm.shareOn = false;
    if (launchForm.sv) {
      launchForm.sv.share = "";
      launchForm.sv.servers = "1";
    } /* sharing is chosen each time */
    launchForm.flowOn = !((kind || launchForm.kind) === "recipe" && launchForm.rc.prepOnly);
  } /* Tokenize data opened from Datasets stands alone: no step bar */
  startGo(kind || launchForm.kind);
  if (run) {
    launchForm.run = run;
    launchForm.pick = run;
    launchForm.evalSel = [run];
  }
  var cached = launchForm.opts || pathOpts;
  if (cached) {
    launchForm.opts = cached;
    renderStart();
    if (!$("#startbox").open) $("#startbox").showModal();
  } /* open at once with what the page has */
  api("api/launch", { headers: { "X-Requested-With": "bhaskera" } })
    .then(function (r) {
      launchForm.opts = r.j;
      pathOpts = r.j;
    })
    .catch(function () {
      if (!cached)
        launchForm.opts = {
          enabled: false,
          reason: "The page could not reach the hub.",
          recipes: [],
          runs: [],
          partitions: [],
        };
    })
    .then(function () {
      var typing =
        document.activeElement &&
        $("#startbox").contains(document.activeElement) &&
        /INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName);
      if (!cached || (!typing && !launchForm.busy)) renderStart();
      if (!$("#startbox").open) $("#startbox").showModal();
    });
}
$("#startclose").addEventListener("click", function () {
  $("#startbox").close();
});
$("#startkind").addEventListener("click", function (e) {
  var b = e.target.closest(".choice");
  if (b) {
    launchForm.kind = b.getAttribute("data-k");
    launchForm.hours = "";
    launchForm.part = "";
    launchForm.nodelist = "";
    renderStart();
  }
});
$("#startfields").addEventListener("click", function (e) {
  var b = e.target.closest("button");
  if (!b) return;
  if (b.hasAttribute("data-n")) {
    launchForm.nodes = parseInt(b.getAttribute("data-n"), 10);
    renderStart();
  } else if (b.hasAttribute("data-who")) {
    launchForm.shareOn = b.getAttribute("data-who") === "key";
    renderStart();
    var sn = $("#f-share");
    if (sn) sn.focus();
  } else if (b.hasAttribute("data-h")) {
    launchForm.hours = b.getAttribute("data-h");
    renderStart();
  } else if (b.hasAttribute("data-smore")) {
    var si = (launchForm.serveMore || []).indexOf(b.getAttribute("data-smore"));
    if (si >= 0) launchForm.serveMore.splice(si, 1);
    renderStart();
  } else if (b.hasAttribute("data-alltests")) {
    launchForm.allTests = b.getAttribute("data-alltests") === "1";
    renderStart();
  } else if (b.hasAttribute("data-t")) {
    var t = b.getAttribute("data-t");
    launchForm.tasks[t] = !launchForm.tasks[t];
    renderStart();
  } else if (b.hasAttribute("data-q")) {
    launchForm.quick = b.getAttribute("data-q") === "1";
    launchForm.limitOwn = "";
    renderStart();
  } else if (b.hasAttribute("data-ownk")) {
    launchForm.own.kind = b.getAttribute("data-ownk");
    renderStart();
  } else if (b.hasAttribute("data-owntest")) {
    launchForm.own.data = b.getAttribute("data-owntest");
    if (!launchForm.own.name) launchForm.own.name = b.getAttribute("data-ownname");
    renderStart();
  } else if (b.hasAttribute("data-method")) {
    launchForm.rc.method = b.getAttribute("data-method");
    if (launchForm.rc.tuning === "full" && (launchForm.rc.method === "qlora" || launchForm.rc.method === "pipeline")) {
      launchForm.rc.tuning = "lora";
      setTuningLr("lora");
    }
    renderStart();
  } else if (b.hasAttribute("data-tuning")) {
    var tn = b.getAttribute("data-tuning");
    launchForm.rc.tuning = tn;
    setTuningLr(tn);
    if (tn === "full") {
      launchForm.rc.ckpt = "on";
      if (launchForm.rc.method === "qlora" || launchForm.rc.method === "pipeline")
        launchForm.rc.method = launchForm.rc.kind === "multimodal" ? "fsdp" : "fsdp";
    }
    renderStart();
  } else if (b.hasAttribute("data-reco")) {
    var rm = (launchForm.rc.model || "").trim();
    if (!rm) {
      launchForm.rc.reco = { err: "Pick or type a base model first." };
      renderStart();
      return;
    }
    launchForm.rc.reco = { busy: true };
    renderStart();
    postLaunch({
      kind: "tool",
      tool: "recommend",
      model: rm,
      json: true,
      full: launchForm.rc.tuning === "full",
      gpu: launchForm.gpu || (launchForm.opts || {}).default_gpu || "",
    })
      .then(function (x) {
        var d = x.j && x.j.data;
        if (!d) {
          launchForm.rc.reco = {
            err: (x.j && (x.j.error || x.j.output)) || "Could not work out a setup for that model.",
          };
          renderStart();
          return;
        }
        var meth =
            d.quantization === "qlora" ? "qlora" : d.strategy === "fsdp" && d.hsdp_shard_size ? "hsdp" : d.strategy,
          avail = Object.keys((launchForm.opts && launchForm.opts.methods) || {}).filter(function (m) {
            return methodOk(launchForm.opts, m, launchForm.rc.kind);
          });
        if (avail.indexOf(meth) < 0 && meth === "hsdp") meth = "fsdp";
        if (avail.indexOf(meth) >= 0) launchForm.rc.method = meth;
        if (meth === "hsdp") launchForm.rc.hsdp = String(d.hsdp_shard_size);
        launchForm.rc.tuning = d.method === "full" ? "full" : "lora";
        if (launchForm.rc.tuning === "full") launchForm.rc.ckpt = "on";
        launchForm.rc.reco = {
          data: d,
          say:
            ({ qlora: "QLoRA", ddp: "DDP", fsdp: "FSDP2", hsdp: "HSDP", pipeline: "Pipeline" }[meth] || meth) +
            ", " +
            (d.method === "full" ? "full fine-tune" : "LoRA"),
        };
        renderStart();
      })
      .catch(function () {
        launchForm.rc.reco = { err: "The page could not reach the hub." };
        renderStart();
      });
  } else if (b.hasAttribute("data-dmode")) {
    launchForm.rc.dataMode = b.getAttribute("data-dmode");
    renderStart();
  } else if (b.hasAttribute("data-kind")) {
    launchForm.rc.kind = b.getAttribute("data-kind");
    renderStart();
  } else if (b.hasAttribute("data-mod")) {
    var mm = b.getAttribute("data-mod"),
      ix = launchForm.rc.mods.indexOf(mm);
    if (ix >= 0) launchForm.rc.mods.splice(ix, 1);
    else launchForm.rc.mods.push(mm);
    renderStart();
  } else if (b.id === "f-rload") {
    loadBase();
  } else if (b.id === "f-advuse") {
    var ad = (launchForm.advice || {}).data;
    if (ad && ad.use) {
      launchForm.svOwn = false;
      useAdvice(ad.use);
      renderStart();
    }
  } else if (b.hasAttribute("data-steps")) {
    launchForm.rc.steps = b.getAttribute("data-steps");
    renderStart();
  } else if (b.hasAttribute("data-lr")) {
    launchForm.rc.lr = b.getAttribute("data-lr");
    renderStart();
  } else if (b.hasAttribute("data-rank")) {
    launchForm.rc.rank = b.getAttribute("data-rank");
    renderStart();
  } else if (b.hasAttribute("data-ckpt")) {
    launchForm.rc.ckpt = b.getAttribute("data-ckpt");
    renderStart();
  } else if (b.hasAttribute("data-rawpick")) {
    var rp = b.getAttribute("data-rawpick"),
      rl = b.getAttribute("data-rawlay");
    launchForm.rc.raw.train = rp;
    launchForm.rc.raw.pick = b.getAttribute("data-rawkey") || "custom";
    launchForm.rc.raw.val = b.getAttribute("data-rawval") || ""; /* never keep the last dataset's validation file */
    if (rl === "image_folder") {
      launchForm.rc.kind = "multimodal";
      launchForm.rc.raw.format = "caption";
      if (launchForm.rc.mods.indexOf("image") < 0) launchForm.rc.mods = ["image"];
    }
    if (
      rl &&
      [
        "chatml",
        "alpaca",
        "sharegpt",
        "prompt_completion",
        "dolly",
        "qa",
        "scored_response",
        "tool_calling",
        "reasoning",
      ].indexOf(rl) >= 0
    )
      launchForm.rc.raw.format = rl;
    renderStart();
    if (!rp && $("#f-rawtrain")) $("#f-rawtrain").focus();
  } else if (b.hasAttribute("data-fmt")) {
    launchForm.rc.raw.format = b.getAttribute("data-fmt");
    renderStart();
  } else if (b.id === "f-rawgo") {
    prepareData();
  } else if (b.hasAttribute("data-mixadd")) {
    var mr = launchForm.rc;
    mr.mix = (mr.mix || []).concat([{ path: "", other: false, typed: "", weight: "" }]);
    renderStart();
  } else if (b.hasAttribute("data-mixdel")) {
    var md = launchForm.rc;
    md.mix.splice(+b.getAttribute("data-mixdel"), 1);
    if (!md.mix.length) md.trainWeight = "";
    renderStart();
  } else if (b.hasAttribute("data-prepnew")) {
    launchForm.rc.prepOnly = true;
    renderStart();
  } else if (b.hasAttribute("data-name")) {
    launchForm.regname = b.getAttribute("data-name");
    launchForm.regnameFor = launchForm.run;
    renderStart();
  } else if (b.hasAttribute("data-step")) {
    launchForm.step = parseInt(b.getAttribute("data-step"), 10);
    showResume();
  } else if (b.hasAttribute("data-tool")) {
    launchForm.tl.tool = b.getAttribute("data-tool");
    renderStart();
  } else if (b.hasAttribute("data-tmode")) {
    launchForm.tl.mode = b.getAttribute("data-tmode");
    renderStart();
  } else if (b.hasAttribute("data-tfmt")) {
    if ($("#f-tinput")) launchForm.tl.input = $("#f-tinput").value.trim();
    launchForm.tl.format = b.getAttribute("data-tfmt");
    renderStart();
  } else if (b.hasAttribute("data-tpick")) {
    var tp = b.getAttribute("data-tpick");
    launchForm.tl.input = tp;
    launchForm.tl.pick = b.getAttribute("data-tkey") || "custom";
    if (b.getAttribute("data-tlay")) launchForm.tl.format = b.getAttribute("data-tlay");
    renderStart();
    if (!tp && $("#f-tinput")) $("#f-tinput").focus();
  } else if (b.hasAttribute("data-swmode")) {
    launchForm.sw.mode = b.getAttribute("data-swmode");
    renderStart();
  } else if (b.id === "f-swadd") {
    launchForm.sw.rows.push({ k: "", v: "" });
    renderStart();
  } else if (b.hasAttribute("data-swdel")) {
    launchForm.sw.rows.splice(parseInt(b.getAttribute("data-swdel"), 10), 1);
    if (!launchForm.sw.rows.length) launchForm.sw.rows.push({ k: "", v: "" });
    renderStart();
  } else if (b.hasAttribute("data-run")) {
    var rid = b.getAttribute("data-run");
    if (launchForm.kind === "eval") {
      var at = launchForm.evalSel.indexOf(rid);
      if (at >= 0) {
        if (launchForm.evalSel.length > 1) launchForm.evalSel.splice(at, 1);
      } else launchForm.evalSel.push(rid);
      var lastRun = launchForm.evalSel
        .filter(function (x) {
          return x.indexOf("m:") < 0;
        })
        .pop();
      if (lastRun) launchForm.run = lastRun;
    } else launchForm.run = rid;
    renderStart();
  } else if (b.id === "f-tgo") {
    addOwnTest();
  } else if (b.id === "f-maddgo") {
    var mp = val("f-mpath");
    if (mp) {
      var id = "m:" + mp;
      if (launchForm.evalSel.indexOf(id) < 0) launchForm.evalSel.push(id);
      launchForm.mpath = "";
      launchForm.addCustom = false;
      renderStart();
    }
  }
});
$("#startfields").addEventListener("change", function (e) {
  if (e.target.id === "f-lang") {
    launchForm.lang = e.target.value;
    renderStart();
    var lg = $("#f-lang");
    if (lg) lg.focus();
  } else if (e.target.id === "f-runsel") {
    launchForm.run = e.target.value;
    renderStart();
  } else if (e.target.id === "f-ckpt") {
    launchForm.ckpt = e.target.value;
  } else if (e.target.id === "f-runadd" && e.target.value) {
    var v = e.target.value;
    if (v === "custom") launchForm.addCustom = true;
    else if (launchForm.evalSel.indexOf(v) < 0) launchForm.evalSel.push(v);
    renderStart();
  } else if (e.target.classList.contains("svin")) {
    svRead(e.target);
    if (e.target.id === "f-gpus" && launchForm.sv.tp && launchForm.sv.gpus % launchForm.sv.tp) launchForm.sv.tp = "";
    if (/^f-(engine|gpus|tp|snodes|quant|spread)$/.test(e.target.id)) launchForm.svOwn = true;
    if (/^f-(engine|gpus|tp|snodes|servers|quant|sctx|trust|spread)$/.test(e.target.id)) {
      var fid = e.target.id;
      renderStart();
      var fe = $("#" + fid);
      if (fe) fe.focus();
    }
  } else if (e.target.id === "f-pick") {
    launchForm.pick = e.target.value;
    launchForm.ckpt = "";
    renderStart();
  } else if (e.target.id === "f-smoreadd" && e.target.value) {
    var sm = (launchForm.serveMore = launchForm.serveMore || []);
    if (sm.indexOf(e.target.value) < 0 && sm.length < 7) sm.push(e.target.value);
    renderStart();
  } else if (e.target.id === "f-mpath") {
    launchForm.mpath = e.target.value.trim();
    if (launchForm.kind === "serve") renderStart();
  }
});
$("#startfields").addEventListener("input", function (e) {
  if (e.target.id === "f-mpath") launchForm.mpath = e.target.value.trim();
  if (e.target.classList.contains("svin") && e.target.type === "number") {
    svRead(e.target);
    if (e.target.id === "f-snodes") {
      showSum();
      drawNodePane();
    }
  }
  if (e.target.id === "f-limit") {
    var lv = parseInt(e.target.value, 10);
    launchForm.limitOwn = lv > 0 ? Math.min(lv, 100000) : "";
    [].forEach.call(document.querySelectorAll("#startfields [data-q]"), function (c) {
      c.setAttribute(
        "aria-pressed",
        String(!launchForm.limitOwn && (c.getAttribute("data-q") === "1") === launchForm.quick),
      );
    });
  }
  if (e.target.id === "f-nodes") {
    var n = parseInt(e.target.value, 10);
    launchForm.nodes = n || launchForm.nodes;
    showSum();
    drawNodePane();
  } else if (e.target.id === "f-hours") {
    launchForm.hours = e.target.value.trim();
    showSum();
  }
  if (launchForm.kind === "resume") showSum();
  else if (e.target.id === "f-recipe") {
    launchForm.recipe = e.target.value;
    var rg = ((launchForm.opts || {}).recipes || []).filter(function (x) {
      return x.file === launchForm.recipe;
    })[0];
    if (
      rg &&
      rg.gpu &&
      rg.gpu !== (launchForm.gpu || (launchForm.opts || {}).default_gpu) &&
      ((launchForm.opts || {}).gpu_types || []).some(function (t) {
        return t.name === rg.gpu;
      })
    ) {
      launchForm.gpu = rg.gpu;
      launchForm.part = "";
      launchForm.nodelist = "";
      renderStart();
    } else fillInfo();
  } else if (e.target.id === "f-note") {
    launchForm.note = e.target.value;
  } else if (e.target.id === "f-alias") {
    launchForm.alias = e.target.value.trim();
    showSum();
  } else if (e.target.id === "f-name") {
    launchForm.regname = e.target.value.trim();
    launchForm.regnameFor = launchForm.run;
  } else if (e.target.id === "f-swname") {
    launchForm.sw.name = e.target.value.trim();
    showSum();
  } else if (e.target.id === "f-swtrials") {
    launchForm.sw.trials = e.target.value.trim();
    showSum();
  } else if (e.target.hasAttribute("data-swk")) {
    launchForm.sw.rows[parseInt(e.target.getAttribute("data-swk"), 10)].k = e.target.value;
    showSum();
  } else if (e.target.hasAttribute("data-swv")) {
    launchForm.sw.rows[parseInt(e.target.getAttribute("data-swv"), 10)].v = e.target.value;
    showSum();
  } else if (e.target.id === "f-rname") {
    launchForm.rc.name = e.target.value.trim();
  } else if (e.target.id === "f-rsave") {
    launchForm.rc.save = e.target.value.trim();
  } else if (e.target.id === "f-rpname") {
    launchForm.rc.pname = e.target.value.trim();
    var pw = $("#f-rpwarn");
    if (pw) {
      pw.hidden = !pnameTaken(launchForm.rc.pname);
      pw.textContent = pnameWarn(launchForm.rc.pname);
    }
  } else if (e.target.id === "f-rmodel") {
    launchForm.rc.model = e.target.value.trim();
  } else if (e.target.id === "f-rmodelsel") {
    var mv = e.target.value,
      mm = (launchForm.opts.model_catalog || []).filter(function (x) {
        return x.path === mv;
      })[0];
    if (mv === "__other") {
      launchForm.rc.modelOther = true;
      launchForm.rc.model = "";
    } else {
      launchForm.rc.modelOther = false;
      launchForm.rc.model = mv;
      if (mm) launchForm.rc.kind = mm.kind;
    }
    renderStart();
  } else if (e.target.id === "f-rtrain") {
    if (e.target.value === "__other") {
      launchForm.rc.trainOther = true;
    } else {
      launchForm.rc.trainOther = false;
      launchForm.rc.train = e.target.value;
      launchForm.rc.trainPicked = true;
    }
    renderStart();
  } else if (e.target.id === "f-rval") {
    launchForm.rcValTouched = true;
    if (e.target.value === "__other") {
      launchForm.rc.valOther = true;
    } else {
      launchForm.rc.valOther = false;
      launchForm.rc.val = e.target.value;
    }
    renderStart();
  } else if (e.target.id === "f-rtrain-path") {
    launchForm.rc.trainPath = e.target.value.trim();
  } else if (/^f-mix[wp]\d*$/.test(e.target.id)) {
    var mi = e.target.id.slice(6),
      mt = e.target.value.trim(),
      mf = launchForm.rc;
    if (mi === "") mf.trainWeight = mt;
    else if (e.target.id.charAt(5) === "w") mf.mix[+mi].weight = mt;
    else mf.mix[+mi].typed = mt;
    var ms = $("#f-mixsay");
    if (ms) ms.textContent = mixSay(mf);
  } else if (e.target.hasAttribute && e.target.hasAttribute("data-mixsel")) {
    var mx = launchForm.rc.mix[+e.target.getAttribute("data-mixsel")];
    if (e.target.value === "__other") mx.other = true;
    else {
      mx.other = false;
      mx.path = e.target.value;
    }
    renderStart();
  } else if (e.target.id === "f-rval-path") {
    launchForm.rc.valPath = e.target.value.trim();
  } else if (e.target.id === "f-rsteps") {
    if (e.target.value.trim()) launchForm.rc.steps = e.target.value.trim();
  } else if (e.target.id === "f-rlr") {
    if (e.target.value.trim()) launchForm.rc.lr = e.target.value.trim();
  } else if (e.target.id === "f-rrank") {
    if (e.target.value.trim()) launchForm.rc.rank = e.target.value.trim();
  } else if (e.target.id === "f-rbatch") {
    launchForm.rc.batch = e.target.value.trim();
  } else if (e.target.id === "f-rkeep") {
    launchForm.rc.keep = e.target.value.trim();
  } else if (e.target.id === "f-rckdir") {
    launchForm.rc.ckdir = e.target.value;
  } else if (e.target.id === "f-raccum") {
    launchForm.rc.accum = e.target.value.trim();
  } else if (e.target.id === "f-revery") {
    launchForm.rc.every = e.target.value.trim();
  } else if (e.target.id === "f-revals") {
    launchForm.rc.evals = e.target.value.trim();
  } else if (e.target.id === "f-rawtrain") {
    launchForm.rc.raw.train = e.target.value.trim();
  } else if (e.target.id === "f-rawval") {
    launchForm.rc.raw.val = e.target.value.trim();
  } else if (e.target.id === "f-rawseq") {
    launchForm.rc.raw.seq = e.target.value.trim();
  } else if (e.target.id === "f-tname") {
    launchForm.own.name = e.target.value.trim();
  } else if (e.target.id === "f-tdata") {
    launchForm.own.data = e.target.value.trim();
  } else if (e.target.id === "f-tname" && launchForm.own) {
    launchForm.own.name = e.target.value.trim();
  } else if (e.target.id === "f-tq") {
    launchForm.own.q = e.target.value.trim();
  } else if (e.target.id === "f-ta") {
    launchForm.own.a = e.target.value.trim();
  } else if (e.target.id === "f-skipbase") {
    launchForm.skipBase = e.target.checked;
  } else if (e.target.id === "f-shots") {
    launchForm.shots = e.target.value.trim();
  } else if (e.target.id === "f-gpu") {
    launchForm.gpu = e.target.value;
    if (launchForm.rc && launchForm.rc.reco) launchForm.rc.reco = null;
    launchForm.part = "";
    launchForm.nodelist = "";
    renderStart();
  } else if (e.target.id === "f-part") {
    launchForm.part = e.target.value;
    showSum();
    drawNodePane();
  } else if (e.target.id === "f-nodelist") {
    launchForm.nodelist = e.target.value;
    drawNodePane();
  } else if (e.target.id === "f-resv") {
    launchForm.resv = e.target.value.trim();
    localStorage.setItem("exaai.reservation", launchForm.resv);
  } else if (/^f-ev(bs|dt|gp|td|nd)$/.test(e.target.id)) {
    launchForm.evx = launchForm.evx || {};
    launchForm.evx[e.target.id.slice(4)] = e.target.value.trim();
    if (e.target.id === "f-evnd") {
      showSum();
      drawNodePane();
    }
  } else if (e.target.id === "f-rawmedia") {
    launchForm.rc.raw.media = e.target.value.trim();
  } else if (e.target.id === "f-rhsdp") {
    launchForm.rc.hsdp = e.target.value.trim();
  } else if (e.target.id === "f-rep") {
    launchForm.rc.ep = e.target.value.trim();
  } else if (e.target.id === "f-rcp") {
    launchForm.rc.cp = e.target.value.trim();
  } else if (e.target.id === "f-rstages") {
    launchForm.rc.stages = e.target.value.trim();
  } else if (e.target.id === "f-rmicro") {
    launchForm.rc.micro = e.target.value.trim();
  } else if (e.target.id === "f-ryaml") {
    launchForm.rc.yaml = e.target.value;
    launchForm.rc.copy = launchForm.rc.copy && !!launchForm.rc.base;
  } else if (e.target.id === "f-rbase") {
    launchForm.rc.base = e.target.value;
  } else if (e.target.id === "f-rfind") {
    filterSettings(e.target.value);
  } else if (e.target.hasAttribute("data-set")) {
    setSetting(e.target);
  }
});
function setSetting(el) {
  var k = el.getAttribute("data-set"),
    v = el.value.trim();
  if (v === "") delete launchForm.rc.settings[k];
  else launchForm.rc.settings[k] = v;
  var n = Object.keys(launchForm.rc.settings).length,
    c = $("#f-setcount");
  if (c) c.textContent = n ? n + " changed" : "";
}
function filterSettings(q) {
  q = q.trim().toLowerCase();
  var groups = document.querySelectorAll("#f-setlist .setgroup");
  Array.prototype.forEach.call(groups, function (g) {
    var any = false;
    Array.prototype.forEach.call(g.querySelectorAll(".setrow"), function (r) {
      var on = !q || r.getAttribute("data-find").indexOf(q) >= 0;
      r.hidden = !on;
      if (on) any = true;
    });
    g.hidden = !any;
  });
}
$("#startfields").addEventListener(
  "toggle",
  function (e) {
    if (e.target.id === "sv-adv") {
      launchForm.svOpen = e.target.open;
      return;
    }
    var k = e.target.getAttribute && e.target.getAttribute("data-od");
    if (!k || launchForm.kind !== "recipe") return;
    var was = !!launchForm.rc.open[k];
    launchForm.rc.open[k] = e.target.open;
    if (k === "all" && e.target.open && !was) renderStart();
  },
  true,
);
$("#startcheck").addEventListener("click", function () {
  send("check");
});
$("#startgo").addEventListener("click", function () {
  if (launchForm.kind === "recipe" && launchForm.rc.prepOnly) {
    prepareData();
    return;
  }
  send("start");
});
