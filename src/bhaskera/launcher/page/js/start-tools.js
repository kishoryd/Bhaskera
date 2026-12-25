var SWEEP_OPTIONS = [
  "training.lr",
  "lora.r",
  "lora.alpha",
  "lora.dropout",
  "training.batch_size",
  "training.grad_accum_steps",
  "training.max_steps",
  "training.weight_decay",
  "training.warmup_steps",
  "data.seq_len",
];
function sweepValue(t) {
  t = t.trim();
  var m = t.match(/^(uniform|loguniform|int)\s+(\S+)\s+(\S+)$/);
  if (m) {
    var o = {};
    o[m[1]] = [Number(m[2]), Number(m[3])];
    return o;
  }
  if (t === "true") return true;
  if (t === "false") return false;
  if (/^-?\d+(\.\d+)?([eE][-+]?\d+)?$/.test(t)) return Number(t);
  return t;
}
function sweepParams() {
  var out = {},
    random = launchForm.sw.mode === "random";
  launchForm.sw.rows.forEach(function (r) {
    var k = r.k.trim(),
      v = r.v.trim();
    if (!k || !v) return;
    if (random && /^(uniform|loguniform|int)\s/.test(v)) {
      out[k] = sweepValue(v);
      return;
    }
    out[k] = v
      .split(",")
      .map(sweepValue)
      .filter(function (x) {
        return x !== "";
      });
  });
  return out;
}
function sweepCount() {
  var p = sweepParams(),
    keys = Object.keys(p);
  if (!keys.length) return 0;
  if (launchForm.sw.mode === "random") return parseInt(launchForm.sw.trials, 10) || 0;
  return keys.reduce(function (n, k) {
    return n * (Array.isArray(p[k]) ? p[k].length : 1);
  }, 1);
}
function sweepForm(o) {
  var sw = launchForm.sw,
    rs = (o.recipes || []).filter(function (r) {
      return r.ready;
    });
  if (
    !rs.some(function (r) {
      return r.file === launchForm.recipe;
    })
  )
    launchForm.recipe = "";
  var rows = sw.rows
    .map(function (r, i) {
      return (
        '<div class="chips" style="margin-bottom:6px"><input type="text" data-swk="' +
        i +
        '" list="f-swopts" value="' +
        esc(r.k) +
        '" placeholder="training.lr" style="width:190px">' +
        '<input type="text" data-swv="' +
        i +
        '" value="' +
        esc(r.v) +
        '" placeholder="5e-5, 1e-4, 2e-4" style="flex:1;min-width:180px"><button class="btn small" type="button" data-swdel="' +
        i +
        '">Remove</button></div>'
      );
    })
    .join("");
  return (
    '<div class="srow"><label class="lbl req" for="f-recipe">Base recipe</label>' +
    (rs.length
      ? '<select id="f-recipe">' +
        (launchForm.recipe ? "" : '<option value="" selected disabled>Choose a recipe …</option>') +
        rs
          .map(function (r) {
            return (
              '<option value="' +
              esc(r.file) +
              '"' +
              (r.file === launchForm.recipe ? " selected" : "") +
              ">" +
              esc(recipeName(r.file)) +
              "</option>"
            );
          })
          .join("") +
        '</select><div class="sub">Every trial is this recipe with the values below changed.</div>'
      : '<div class="sub">No recipe is ready yet. Use <b>New training job</b> on the Training page first.</div>') +
    "</div>" +
    '<div class="srow"><label class="lbl req" for="f-swname">Sweep name</label><input id="f-swname" type="text" value="' +
    esc(sw.name) +
    '" maxlength="48" placeholder="sweep-1"><div class="sub">The trials are called <code>' +
    esc(sw.name || "name") +
    "-01</code>, <code>-02</code> … and share the tag group = the name, so MLflow shows them side by side.</div></div>" +
    '<div class="srow"><label class="lbl req">Options to try</label>' +
    rows +
    '<datalist id="f-swopts">' +
    SWEEP_OPTIONS.map(function (x) {
      return '<option value="' + x + '">';
    }).join("") +
    "</datalist>" +
    '<button class="btn small" type="button" id="f-swadd"' +
    (sw.rows.length >= 6 ? " disabled" : "") +
    ">Add an option</button>" +
    '<div class="sub">The option as written in a recipe (for example <code>training.lr</code>, <code>lora.r</code>) and the values to try, separated by commas. A mistyped option is refused before anything is queued.</div></div>' +
    '<div class="srow"><label class="lbl">Which combinations</label><div class="chips">' +
    chip("Every combination (grid)", sw.mode === "grid", 'data-swmode="grid"') +
    chip("A random sample", sw.mode === "random", 'data-swmode="random"') +
    (sw.mode === "random"
      ? '<input id="f-swtrials" type="number" min="1" max="64" value="' +
        esc(sw.trials) +
        '" style="width:80px"><span class="muted">trials</span>'
      : "") +
    "</div>" +
    '<div class="sub">' +
    (sw.mode === "grid"
      ? "Grid tries every combination of the values: two options with 3 and 2 values make 6 trials."
      : "A random sample draws that many combinations. A value can also be a range: <code>loguniform 1e-5 1e-3</code>, <code>uniform 0 0.1</code> or <code>int 4 64</code>.") +
    "</div></div>" +
    '<div class="srow"><label class="lbl">Nodes per trial</label><div class="chips">' +
    [1, 2, 4, 8, 16]
      .filter(function (n) {
        return n <= o.max_nodes;
      })
      .map(function (n) {
        return chip(n, launchForm.nodes === n, 'data-n="' + n + '"');
      })
      .join("") +
    '<span class="muted" style="margin:0 4px 0 8px">or</span><input id="f-nodes" type="number" min="1" max="' +
    o.max_nodes +
    '" value="' +
    launchForm.nodes +
    '"></div><div class="sub">Each trial is its own job on this many nodes; they run when the queue has room.</div></div>' +
    '<div class="srow"><label class="lbl">Time limit per trial</label>' +
    hoursRow(["", 1, 2, 6, 12, 24], "") +
    "</div>"
  );
}
function goLabel(k) {
  /* verb and noun: what pressing it starts */
  var tool = launchForm.tl && launchForm.tl.tool;
  return (
    {
      register: "Register model",
      recipe: launchForm.rc.prepOnly ? "Start tokenization" : "Create recipe",
      sweep: "Start sweep",
      train: "Start training",
      resume: "Resume training",
      eval: "Start benchmark",
      serve: launchForm.shareOn ? "Share model" : "Start inference",
    }[k] ||
    (k === "tools"
      ? {
          recommend: "Estimate",
          export: "Save as full model",
          clean: "Start cleaning",
          split: "Split data",
          judge: "Start judge",
        }[tool] || "Start"
      : "Start")
  );
}
function toolsForm(o) {
  var t = launchForm.tl,
    h = "";
  if (t.tool === "recommend") {
    h +=
      '<div class="srow"><label class="lbl req" for="f-tmodel">Model</label><input id="f-tmodel" type="text" list="f-tmodels" value="' +
      esc(t.model || "") +
      '" placeholder="a model folder, or a name such as Qwen3-14B">' +
      '<datalist id="f-tmodels">' +
      (o.model_catalog || [])
        .map(function (m) {
          return '<option value="' + esc(m.path) + '">' + esc(m.name) + "</option>";
        })
        .join("") +
      "</datalist>" +
      '<div class="sub">Answers here, in a few seconds: the training method, how to split the model over GPUs, the nodes and a starting recipe, from the model size, the GPU memory and the benchmarks.</div></div>' +
      '<div class="srow"><label class="lbl" for="f-ttokens">Training tokens, in billions (optional)</label><input id="f-ttokens" type="number" min="0.001" step="any" value="' +
      esc(t.tokensB || "") +
      '" placeholder="e.g. 1.2" style="width:140px"><div class="sub">1 means one billion tokens: the dataset size times the epochs. Adds an estimate of the training time.</div></div>';
  } else if (t.tool === "export") {
    h +=
      '<div class="srow"><label class="lbl req">Trained model</label>' +
      runList() +
      "</div>" +
      '<div class="srow"><label class="lbl" for="f-tname">Folder name</label><input id="f-tname" type="text" value="' +
      esc(t.name || "") +
      '" placeholder="my-model-full" maxlength="64"><div class="sub">Written to <code>exports/&lt;name&gt;</code> in your run folder: an ordinary Hugging Face model folder with the adapter added in, ready for vLLM or to share. Runs as a CPU job.</div></div>';
  } else if (t.tool === "clean" || t.tool === "split") {
    var saved = ((pathOpts && pathOpts.datasets) || [])
      .map(function (d) {
        return { name: d.name, v: d.versions[0] };
      })
      .filter(function (x) {
        return x.v && x.v.kind !== "tokenized" && x.v.status !== "missing";
      });
    var key = function (x) {
      return x.name + " v" + x.v.version;
    };
    var onSaved = saved.some(function (x) {
        return x.v.path === t.input && key(x) === t.pick;
      }),
      custom = !onSaved && (t.pick === "custom" || !!t.input); /* nothing chosen until the user picks */
    h +=
      '<div class="srow"><label class="lbl req">Data</label><div class="chips">' +
      saved
        .map(function (x) {
          return chip(
            key(x),
            t.input === x.v.path && key(x) === t.pick,
            'data-tpick="' +
              esc(x.v.path) +
              '" data-tkey="' +
              esc(key(x)) +
              '" data-tlay="' +
              esc(x.v.layout || "") +
              '" title="' +
              esc(x.v.path) +
              '"',
          );
        })
        .join("") +
      chip("Custom path", custom, 'data-tpick=""') +
      "</div>" +
      (saved.length
        ? ""
        : '<div class="sub">No saved datasets yet: download one under Datasets, or give a path.</div>') +
      "</div>" +
      '<div class="srow"' +
      (custom ? "" : " hidden") +
      '><label class="lbl req" for="f-tinput">Data file or folder</label><input id="f-tinput" data-path="data" type="text" value="' +
      esc(t.input || "") +
      '" placeholder="/scratch/<project>/<username>/data/train.parquet"><div class="sub">JSONL, JSON, CSV, TSV, Parquet, Arrow or plain text, also .gz.</div></div>' +
      (t.tool === "split"
        ? splitFields(t)
        : '<div class="srow"><label class="lbl req">Layout</label><div class="chips">' +
          ["chatml", "alpaca", "sharegpt", "prompt_completion", "text"]
            .concat(["dolly", "qa", "tool_calling", "reasoning"].indexOf(t.format) >= 0 ? [t.format] : [])
            .map(function (f) {
              return chip(f, t.format === f, 'data-tfmt="' + f + '"');
            })
            .join("") +
          "</div></div>" +
          '<div class="srow"><label class="lbl" for="f-tname">Output name</label><input id="f-tname" type="text" value="' +
          esc(t.name || "") +
          '" placeholder="&lt;data folder&gt;-cleaned" maxlength="64"><div class="sub">Written to <code>data/clean/&lt;name&gt;.jsonl</code> and registered under that name in Datasets. Unreadable rows, rows without an answer and duplicates are removed, and the text is repaired.</div></div>' +
          '<div class="srow"><label><input id="f-tpii" type="checkbox"' +
          (t.pii ? " checked" : "") +
          "> Hide personal data: e-mails, phone numbers, card, Aadhaar and social security numbers, IP addresses, passwords and keys</label></div>");
  } else {
    h +=
      '<div class="srow"><label class="lbl req">Trained model</label>' +
      runList() +
      "</div>" +
      '<div class="srow"><label class="lbl req">What to do</label><div class="chips">' +
      chip("Compare with the base model", t.mode === "pairwise", 'data-tmode="pairwise"') +
      chip("Score each answer 1-10", t.mode === "rubric", 'data-tmode="rubric"') +
      chip("Run code tests", t.mode === "code", 'data-tmode="code"') +
      "</div>" +
      '<div class="sub">' +
      (t.mode === "code"
        ? "Your model writes code for small tasks and the code is run against tests, in a locked-down sandbox."
        : "A stronger model reads the answers and decides. Both models run in one job on one node (two GPUs).") +
      "</div></div>" +
      (t.mode !== "code"
        ? '<div class="srow"><label class="lbl req" for="f-tjudge">Judge model</label><select id="f-tjudge">' +
          (t.judge ? "" : '<option value="" selected disabled>Choose a judge model …</option>') +
          (o.model_catalog || [])
            .filter(function (m) {
              return m.kind !== "multimodal";
            })
            .map(function (m) {
              return (
                '<option value="' +
                esc(m.path) +
                '"' +
                (m.path === t.judge ? " selected" : "") +
                ">" +
                esc(m.name + (m.size_gb ? " · " + m.size_gb + " GB" : "")) +
                "</option>"
              );
            })
            .join("") +
          '</select><div class="sub">Pick a model clearly stronger than the one being tested.</div></div>'
        : "") +
      '<div class="srow"><label class="lbl" for="f-tfile">Questions (optional)</label><input id="f-tfile" type="text" value="' +
      esc(t.file || "") +
      '" placeholder="a JSONL file; empty: the sample that comes with ExaAI"></div>' +
      '<div class="srow"><label class="lbl" for="f-tlimit">How many</label><input id="f-tlimit" type="number" min="1" value="' +
      esc(t.limit || "") +
      '" placeholder="all" style="width:110px"></div>';
  }
  return h;
}
function splitFields(t) {
  if (t.test == null) t.test = 2;
  var noTest = Number(t.test) === 0;
  var pct = function (id, v, lbl, tip) {
    return (
      '<label class="lbl" for="' +
      id +
      '">' +
      lbl +
      '</label><div class="chips"><input id="' +
      id +
      '" type="number" min="0" max="49" step="0.5" value="' +
      esc(v) +
      '" style="width:90px"><span class="muted">%</span></div><div class="sub">' +
      tip +
      "</div>"
    );
  };
  return (
    '<div class="srow half">' +
    pct(
      "f-tval",
      t.val != null ? t.val : 2,
      "Validation",
      "Checked during training: eval loss, the best checkpoint and early stopping.",
    ) +
    "</div>" +
    '<div class="srow half"><label class="lbl" for="f-ttogg">Test</label><div class="chips" style="min-height:40px;align-items:center"><label class="tgl"><input type="checkbox" role="switch" id="f-ttogg"' +
    (noTest ? "" : " checked") +
    '><span class="tgl-t" aria-hidden="true"></span><span>' +
    (noTest ? "No test part" : "Keep a test part") +
    "</span></label>" +
    (noTest
      ? ""
      : '<input id="f-ttest" type="number" min="0.5" max="49" step="0.5" value="' +
        esc(t.test) +
        '" style="width:90px;margin-left:8px" aria-label="Test share"><span class="muted">%</span>') +
    "</div>" +
    '<div class="sub">' +
    (noTest
      ? "Only training and validation files are written."
      : "Held out: training never reads it. Score the finished model on it under Evaluation.") +
    "</div></div>" +
    '<div class="srow"><label class="lbl" for="f-tname">Output name</label><input id="f-tname" type="text" value="' +
    esc(t.name || "") +
    '" placeholder="&lt;data&gt;-split" maxlength="64"><div class="sub">Written to <code>data/split/&lt;name&gt;/</code> as train.jsonl, validation.jsonl and test.jsonl, and registered under that name in Datasets. The same seed gives the same split every time.</div></div>' +
    '<div class="srow"><label class="lbl" for="f-tseed">Seed</label><input id="f-tseed" type="number" min="0" value="' +
    esc(t.seed != null ? t.seed : 0) +
    '" style="width:110px"></div>'
  );
}
function slug(t) {
  return (
    String(t)
      .toLowerCase()
      .replace(/[^a-z0-9_.-]+/g, "-")
      .replace(/^[^a-z0-9]+/, "")
      .slice(0, 64) || "model"
  );
}
function stoppedList() {
  var rs = launchForm.opts.stopped || [];
  if (!rs.length) return '<div class="sub">No run has stopped half way.</div>';
  if (
    !rs.some(function (r) {
      return r.run_id === launchForm.run;
    })
  )
    launchForm.run = "";
  return (
    '<select id="f-runsel" class="runsel" aria-label="Run to resume">' +
    (launchForm.run ? "" : '<option value="" selected disabled>Choose a stopped run …</option>') +
    rs
      .map(function (r) {
        var full = runInfo(r.run_id);
        return (
          '<option value="' +
          esc(r.run_id) +
          '"' +
          (r.run_id === launchForm.run ? " selected" : "") +
          ">" +
          esc(r.name + (full.started ? " · " + ago(full.started) : "") + " · " + r.status.toLowerCase()) +
          "</option>"
        );
      })
      .join("") +
    "</select>"
  );
}
function loadResume() {
  var run = launchForm.run,
    box = $("#f-resume");
  if (!box || !run) return;
  box.innerHTML = '<div class="sub">Looking at what the run left behind …</div>';
  launchForm.rinfo = null;
  launchForm.step = 0;
  api("api/resume?run=" + encodeURIComponent(run), { headers: { "X-Requested-With": "bhaskera" } })
    .then(function (r) {
      if (launchForm.run !== run || launchForm.kind !== "resume") return;
      launchForm.rinfo = r.j;
      showResume();
    })
    .catch(function () {
      if ($("#f-resume")) $("#f-resume").innerHTML = '<div class="sub">The page could not reach the hub.</div>';
    });
}
function showResume() {
  var box = $("#f-resume"),
    i = launchForm.rinfo;
  if (!box || !i) return;
  if (i.error) {
    box.innerHTML = '<div class="sub" style="color:var(--bad)">' + esc(i.error) + "</div>";
    return;
  }
  if (!i.resumable) {
    box.innerHTML = '<div class="sub" style="color:var(--bad)">Cannot be resumed: ' + esc(i.why) + "</div>";
    $("#startcheck").disabled = $("#startgo").disabled = true;
    showSum();
    return;
  }
  var steps = (i.steps || []).slice(-6).reverse();
  box.innerHTML =
    '<div class="srow"><div class="sub">' +
    esc(i.recipe) +
    " · " +
    i.nodes +
    (i.nodes === 1 ? " node" : " nodes") +
    " · " +
    i.hours +
    " h · checkpoints at step" +
    (i.steps.length > 1 ? "s " : " ") +
    esc(i.steps.join(", ")) +
    (i.max_steps ? " of " + esc(i.max_steps) : "") +
    "</div></div>" +
    '<div class="srow"><label class="lbl">Continue from</label><div class="chips">' +
    steps
      .map(function (s, k) {
        return chip(
          k === 0 ? "Latest (step " + s + ")" : "Step " + s,
          (launchForm.step || i.latest) === s,
          'data-step="' + s + '"',
        );
      })
      .join("") +
    "</div>" +
    '<div class="sub">An earlier step is for going back before a problem such as a loss spike. The checkpoints after it are set aside, not deleted.</div></div>' +
    '<div class="srow"><label class="lbl">Nodes and time</label><div class="chips"><input id="f-nodes" type="number" min="1" max="' +
    launchForm.opts.max_nodes +
    '" value="' +
    i.nodes +
    '"><span class="muted">nodes</span> <input id="f-hours" type="number" min="1" max="' +
    launchForm.opts.max_hours +
    '" value="' +
    i.hours +
    '"><span class="muted">hours</span></div>' +
    '<div class="sub">The recipe is read again when the job starts: change it first to change something, for example a lower learning rate.</div></div>';
  $("#startcheck").disabled = $("#startgo").disabled = !launchForm.opts.enabled;
  showSum();
}
function fillInfo() {
  var el = $("#f-recipe-info");
  if (!el) return;
  var r = (launchForm.opts.recipes || []).filter(function (x) {
    return x.file === val("f-recipe");
  })[0];
  el.textContent = r ? [r.model, r.method, r.strategy].filter(Boolean).join(" · ") : "";
}
function showSum() {
  var el = $("#startsum");
  if (!el) return;
  var o = launchForm.opts,
    g = o.gpus_per_node,
    bits = [],
    warn = false;
  el.hidden = false;
  if (launchForm.kind === "recipe" && launchForm.rc.prepOnly) {
    el.textContent = "";
    el.hidden = true;
    return;
  }
  if (launchForm.kind === "tools" && launchForm.tl && /^(export|clean|split)$/.test(launchForm.tl.tool)) {
    /* tool.sbatch: one node, CPUs only, one hour */
    el.className = "ssum";
    el.textContent = "1 CPU job, no GPUs  ·  1 h at most";
    return;
  }
  if (launchForm.kind === "recipe") {
    var rc = launchForm.rc;
    el.className = "ssum";
    var lab = [
      o.methods && o.methods[rc.method] ? o.methods[rc.method].label : "",
      rc.kind === "multimodal" ? "multimodal" : "",
      rc.tuning === "full" ? "all weights" : "",
    ]
      .filter(Boolean)
      .join(", ");
    var tc = (o.caches || []).filter(function (c) {
        return c.path === rc.train;
      })[0],
      mname = (rc.model || "").split("/").filter(Boolean).pop() || "the model";
    if ((rc.mix || []).length)
      tc = mixAll(rc).reduce(
        function (a, m) {
          var c = (o.caches || []).filter(function (x) {
            return x.path === m.path;
          })[0];
          return a && c && c.rows != null ? { rows: a.rows + c.rows } : null;
        },
        { rows: 0 },
      );
    el.textContent =
      rc.method === "custom"
        ? "Saves the recipe exactly as you wrote it. Nothing runs until you start it with Train from a saved recipe."
        : "Saves a recipe that teaches " +
          mname +
          (tc && tc.rows != null ? " with " + Number(tc.rows).toLocaleString() + " examples" : "") +
          " for " +
          rc.steps +
          " steps" +
          (lab ? " (" + lab + ")" : "") +
          ". Nothing runs yet: start it with Train from a saved recipe.";
    return;
  }
  if (launchForm.kind === "sweep") {
    var nt = sweepCount(),
      sn = parseInt(val("f-nodes"), 10) || launchForm.nodes,
      cap = o.starts_per_hour || 12;
    el.className = "ssum" + (nt > cap ? " warn" : "");
    el.textContent =
      nt +
      (nt === 1 ? " trial" : " trials") +
      " · " +
      sn +
      (sn === 1 ? " node" : " nodes") +
      " each" +
      (g ? " · " + nt * sn * g + " GPUs if all run at once" : "") +
      (nt > cap ? " · the page starts at most " + cap + " jobs an hour: use fewer trials, or the terminal" : "");
    return;
  }
  if (launchForm.kind === "register") {
    var rr = runInfo(launchForm.run);
    el.className = "ssum";
    el.textContent = rr.name
      ? "Registers the adapter of " +
        rr.name +
        " as a new version" +
        (launchForm.alias ? ", and points " + launchForm.alias + " at it" : "")
      : "";
    return;
  }
  if (launchForm.kind === "resume") {
    var ri = launchForm.rinfo;
    if (!ri || !ri.resumable) {
      el.className = "ssum";
      el.textContent = "";
      return;
    }
    var rn = parseInt(val("f-nodes"), 10) || ri.nodes,
      rp = planFor(rn);
    bits.push("from step " + (launchForm.step || ri.latest));
    bits.push(rn + (rn === 1 ? " node" : " nodes") + (g ? " · " + rn * g + " GPUs" : ""));
    var rq = null;
    if (rp) {
      bits.push(rp.partition);
      var rs = slotsFor(rp.partition);
      if (rs) {
        rq = slotBits(rs, 1, bits);
        warn = rq.refuse || rq.queue;
      }
    }
    el.className = "ssum" + (warn ? " warn" : "");
    el.textContent = bits.join("  ·  ") + slotSay(rq);
    return;
  }
  var n = launchForm.kind === "train" ? parseInt(val("f-nodes"), 10) || 0 : jobNodes();
  if (!n) {
    el.className = "ssum";
    el.textContent = "";
    return;
  }
  var p = planFor(n);
  if (PLACED[launchForm.kind] && launchForm.part)
    p = gpuParts().filter(function (r) {
      return r.partition === launchForm.part;
    })[0] || { partition: launchForm.part };
  var ne =
    launchForm.kind === "serve"
      ? serverCount() + (launchForm.serveMore || []).length
      : launchForm.kind === "eval"
        ? Math.max(1, launchForm.evalSel.length)
        : 1;
  bits.push(
    (ne > 1 ? ne + " jobs of " : "") +
      n +
      (n === 1 ? " node" : " nodes") +
      (g ? " · " + n * g + " GPUs" : "") +
      (ne > 1 ? " each" : ""),
  );
  var sq = null;
  if (p) {
    bits.push(p.partition);
    var sl = slotsFor(p.partition);
    if (sl) {
      sq = slotBits(sl, ne, bits);
      warn = sq.refuse || sq.queue;
    }
  }
  var hrs = launchForm.hours === "" ? (p && p.max_hours ? p.max_hours : "") : launchForm.hours;
  if (launchForm.kind === "train") bits.push(hrs ? "up to " + hrs + " h" : "time limit of the partition");
  else {
    /* the partition's own limit wins: submit.sh asks Slurm for no more than it allows */
    var want = Number(launchForm.hours || o.default_hours || 2),
      cap = p && p.max_hours && want > p.max_hours ? p.max_hours : 0;
    bits.push(
      (cap || want) +
        " h at most" +
        (cap ? " (the longest a job of this size may run here)" : "") +
        (launchForm.kind === "serve" ? "; loading takes a few minutes" : ""),
    );
  }
  el.className = "ssum" + (warn ? " warn" : "");
  el.textContent = bits.join("  ·  ") + slotSay(sq);
}
function tasksValue() {
  var t = Object.keys(launchForm.tasks).filter(function (k) {
      return launchForm.tasks[k];
    }),
    more = val("f-more")
      .split(",")
      .map(function (x) {
        return x.trim();
      })
      .filter(Boolean);
  return t.concat(more).join(",");
}
