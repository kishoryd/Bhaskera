function renderStart() {
  var o = launchForm.opts,
    k = launchForm.kind,
    h = "";
  launchForm.confirm = false;
  Array.prototype.forEach.call($("#startkind").querySelectorAll(".choice"), function (b) {
    b.setAttribute("aria-pressed", b.getAttribute("data-k") === k ? "true" : "false");
  });
  var ds = $("#startkind .choice[data-k=" + k + "] span");
  $("#startdesc").textContent = ds ? ds.textContent : "";
  /* One job at a time: the dialog shows only the chosen action, named in its title. The other actions are in the menus at the top. */
  var cb = $("#startkind .choice[data-k=" + k + "] b");
  $("#startkind").hidden = true;
  $("#starttitle").textContent =
    k === "tools"
      ? {
          recommend: "Estimate resources",
          export: "Save as full model",
          clean: "Clean and filter data",
          split: "Split data",
          judge: "LLM judge",
        }[launchForm.tl.tool] || "Tool"
      : k === "serve" && launchForm.shareOn
        ? "Share a model"
        : cb
          ? cb.textContent
          : "Start a job";
  if (k === "tools")
    $("#startdesc").textContent =
      {
        recommend: "Method, GPUs, nodes and time for a model",
        export: "Fold the adapter into the base model, as a Hugging Face folder",
        clean: "Drop broken rows and duplicates, mask personal data",
        judge: "A stronger model scores the answers, or code tests check them",
      }[launchForm.tl.tool] || "";
  if (k === "recipe" && !launchForm.rc.prepOnly) {
    var vl = launchForm.rc.kind === "multimodal";
    $("#starttitle").textContent = vl ? "Fine-tune a multimodal model" : "Fine-tune a language model";
    $("#startdesc").textContent = vl
      ? "A model that reads images, video or audio with text"
      : "A model that reads and writes text";
  }
  if (k === "recipe" && launchForm.rc.prepOnly) {
    $("#starttitle").textContent = "Tokenize data";
    $("#startdesc").textContent = "Turn raw files into training data";
  }
  renderSteps();
  /* Check first only where there is something to check: the partition limits of a job, and a recipe */
  var tool = k === "tools" && launchForm.tl.tool;
  $("#startcheck").hidden = !(
    (k === "recipe" && !launchForm.rc.prepOnly) ||
    /^(train|sweep|resume|eval|serve)$/.test(k) ||
    tool === "judge"
  );
  $("#startcheck").title = /^(recipe|train|sweep|resume)$/.test(k)
    ? "Checks the partition limits and the recipe; submits nothing"
    : "Checks the partition limits; submits nothing";
  $("#startgo").hidden = false; /* Tokenization has no separate check */
  var note = $("#startnote");
  note.hidden = o.enabled;
  note.textContent = o.reason || "";
  $("#startout").hidden = true;
  $("#startgo").classList.remove("confirm");
  $("#startgo").textContent = goLabel(k);
  if (k === "recipe") {
    h += recipeForm(o);
  } else if (k === "train") {
    var rs = o.recipes || [],
      ready = rs.filter(function (r) {
        return r.ready;
      }),
      shared = rs.filter(function (r) {
        return !r.ready && r.shared;
      }),
      blocked = rs.filter(function (r) {
        return !r.ready && !r.tokenize && !r.shared;
      });
    var mine = ready;
    ready = ready.concat(shared);
    if (
      !ready.some(function (r) {
        return r.file === launchForm.recipe;
      })
    )
      launchForm.recipe = "";
    h +=
      '<div class="srow"><label class="lbl req" for="f-recipe">Recipe</label>' +
      (ready.length
        ? '<select id="f-recipe">' +
          (launchForm.recipe ? "" : '<option value="" selected disabled>Choose a recipe …</option>') +
          [
            ["Your recipes", mine],
            ["Ready-made, with the shared model and data", shared],
          ]
            .filter(function (g) {
              return g[1].length;
            })
            .map(function (g) {
              return (
                '<optgroup label="' +
                esc(g[0]) +
                '">' +
                g[1]
                  .map(function (r) {
                    return (
                      '<option value="' +
                      esc(r.file) +
                      '"' +
                      (r.file === launchForm.recipe ? " selected" : "") +
                      ">" +
                      esc(recipeName(r.file) + (r.strategy ? " · " + r.strategy : "")) +
                      "</option>"
                    );
                  })
                  .join("") +
                "</optgroup>"
              );
            })
            .join("") +
          '</select><div class="sub" id="f-recipe-info"></div><div class="sub">A recipe is the saved list of choices for one training run.</div><button type="button" class="btn small" id="f-newrecipe" style="margin-top:8px">New recipe</button>'
        : '<div class="sub">No recipe is ready yet.</div><button type="button" class="btn small" id="f-newrecipe" style="margin-top:8px">New recipe</button>') +
      (blocked.length
        ? '<div class="sub">' +
          blocked.length +
          " more " +
          (blocked.length > 1 ? "need" : "needs") +
          " editing first (they still have <code>&lt;project&gt;/&lt;username&gt;</code> placeholders): " +
          blocked
            .slice(0, 3)
            .map(function (r) {
              return esc(recipeName(r.file));
            })
            .join(", ") +
          (blocked.length > 3 ? ", …" : "") +
          "</div>"
        : "") +
      "</div>" +
      '<div class="srow"><label class="lbl">Nodes</label><div class="chips">' +
      [1, 2, 4, 8, 16, 32]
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
      '"></div><div class="sub">A node is one machine' +
      (o.gpus_per_node ? " with " + o.gpus_per_node + " GPUs" : "") +
      ". More nodes train faster but may wait longer in the queue. One or two is plenty for a first run.</div></div>" +
      placementRows(o) +
      '<div class="srow"><label class="lbl">Time limit</label>' +
      hoursRow(["", 1, 2, 6, 12, 24], "") +
      '<div class="sub">The job is stopped when this runs out. Checkpoints are saved along the way, so a stopped run can be resumed.</div></div>' +
      '<div class="srow"><label><input id="f-autorestart" type="checkbox"' +
      (launchForm.autoRestart ? " checked" : "") +
      '> Restart automatically if a node fails</label><div class="sub">When a GPU, the network or a node fails, the job is put back in the queue away from that node and continues from its last checkpoint (at most twice). Out-of-memory and recipe mistakes are not restarted.</div></div>';
  } else if (k === "sweep") {
    h += sweepForm(o);
  } else if (k === "tools") {
    h += toolsForm(o);
  } else if (k === "resume") {
    h +=
      '<div class="srow"><label class="lbl req">Stopped run</label>' +
      stoppedList() +
      '</div><div id="f-resume"></div>';
  } else if (k === "register") {
    h += '<div class="srow"><label class="lbl req">Trained model</label>' + runList() + "</div>";
    if (!launchForm.regname || launchForm.regnameFor !== launchForm.run) {
      launchForm.regname = slug(runInfo(launchForm.run).name || "model");
      launchForm.regnameFor = launchForm.run;
    }
    var known = o.models || [];
    h +=
      '<div class="srow"><label class="lbl req" for="f-name">Registry name</label><input id="f-name" type="text" value="' +
      esc(launchForm.regname) +
      '" maxlength="64">' +
      (known.length
        ? '<div class="chips" style="margin-top:8px">' +
          known
            .map(function (m) {
              return chip(
                m.name + " (" + m.versions + (m.versions === 1 ? " version" : " versions") + ")",
                launchForm.regname === m.name,
                'data-name="' + esc(m.name) + '"',
              );
            })
            .join("") +
          '</div><div class="sub">Pick one to add a new version to it.</div>'
        : '<div class="sub">The first version creates the model.</div>') +
      "</div>" +
      '<div class="srow"><label class="lbl" for="f-alias">Alias (optional)</label><input id="f-alias" type="text" list="f-aliases" value="' +
      esc(launchForm.alias) +
      '" maxlength="32" placeholder="a name of your choice, for example the stage it is in">' +
      '<datalist id="f-aliases">' +
      aliasNames()
        .map(function (a) {
          return '<option value="' + esc(a) + '">';
        })
        .join("") +
      "</datalist>" +
      '<div class="sub">An alias is a label you choose that points at one version; move it to a newer version later. ' +
      (aliasNames().length ? "Already in use: " + esc(aliasNames().join(", ")) + ". " : "") +
      "Chat and benchmark accept <code>name@alias</code>.</div></div>" +
      '<div class="srow"><label class="lbl" for="f-note">Hand-off note (optional)</label><textarea id="f-note" rows="4" maxlength="2000" style="width:100%" placeholder="What is this model for? Which data was it trained on? Anything the next person should know, such as limits or things it gets wrong.">' +
      esc(launchForm.note) +
      "</textarea>" +
      '<div class="sub">Kept with the version in the registry, together with the base model, settings and scores that are filled in for you, so whoever picks it up knows what it is and how to use it.</div></div>';
  } else {
    var cat = (o.model_catalog || []).filter(function (m) {
        return k !== "eval" || m.kind !== "multimodal";
      }),
      mp = modelPicker(k, cat),
      base = mp.base,
      hasRuns = !base;
    h +=
      '<div class="srow"><label class="lbl req">' +
      (k === "eval" ? "Models" : "Model") +
      "</label>" +
      mp.html +
      "</div>" +
      (k === "serve" ? '<div id="advbox"></div>' : "");
    if (k === "eval")
      h +=
        '<div class="srow"><label class="lbl req">Tests</label><div class="chips">' +
        testChips(o) +
        "</div>" +
        langChips() +
        '<div style="margin-top:8px"><input id="f-more" type="text" placeholder="other test names, separated by commas"></div>' +
        evTd(o) +
        (launchForm.own.open
          ? '<div data-own="1" style="margin-top:12px"><div class="subhead">Add a test of your own</div><div><div class="sub">It becomes a test you can tick above and use on any model.</div>' +
            '<div class="chips" style="margin-top:8px">' +
            chip("Questions and answers", launchForm.own.kind !== "text", 'data-ownk="qa"') +
            chip("Held-out test data", launchForm.own.kind === "text", 'data-ownk="text"') +
            "</div>" +
            (launchForm.own.kind === "text" ? ownTestPicks() : "") +
            '<input id="f-tname" type="text" value="' +
            esc(launchForm.own.name) +
            '" placeholder="name of the test, for example my_support_questions" style="margin-top:8px">' +
            '<input id="f-tdata" data-path="data" type="text" value="' +
            esc(launchForm.own.data) +
            '" placeholder="/scratch/<project>/<username>/data/my_test.jsonl" style="margin-top:6px">' +
            '<div class="chips" style="margin-top:8px">' +
            (launchForm.own.kind === "text"
              ? '<span class="muted">Scored on how well the model predicts the held-out text: perplexity and bits per byte, lower is better.</span>'
              : '<label class="muted">Question field <input id="f-tq" type="text" value="' +
                esc(launchForm.own.q) +
                '" style="width:110px"></label><label class="muted">Answer field <input id="f-ta" type="text" value="' +
                esc(launchForm.own.a) +
                '" style="width:110px"></label>') +
            '<button class="btn small" id="f-tgo" type="button">Add the test</button></div></div></div>'
          : "") +
        '<div class="sub">The test data must be downloaded once: <code>python -m bhaskera.launcher.evaluate prepare --tasks &lt;names&gt;</code></div></div>' +
        '<div class="srow"><label class="lbl" for="f-limit">Examples per test</label><div class="chips">' +
        chip("200 · quick check", launchForm.quick && !launchForm.limitOwn, 'data-q="1"') +
        chip("All · full test", !launchForm.quick && !launchForm.limitOwn, 'data-q="0"') +
        '<span class="muted" style="margin:0 4px 0 8px">or</span><input id="f-limit" type="number" min="1" max="100000" step="1" value="' +
        esc(launchForm.limitOwn || "") +
        '" placeholder="number"></div>' +
        '<div class="sub">How many questions of each test to ask. Fewer is quicker but the score is rougher; all gives the score you can quote.</div></div>';
    h +=
      '<div class="srow"><label class="lbl">Stop after</label>' +
      hoursRow([1, 2, 4, 8], o.default_hours || 2) +
      "</div>" +
      (k === "eval" ? evRes(o) + placementRows(o) : "") +
      (k === "serve"
        ? serveRows(o, hasRuns && !base)
        : '<div class="srow"><details open><summary>More options</summary><label><input id="f-samples" type="checkbox" checked> Keep every answer, to review the mistakes afterwards</label><label><input id="f-4bit" type="checkbox"> Load the model in 4-bit (as QLoRA trained it)</label><label><input id="f-skipbase" type="checkbox"' +
          (launchForm.skipBase ? " checked" : "") +
          '> Only the tuned model: skip the base model (quicker, but nothing to compare with)</label><label>Examples shown in each question <input id="f-shots" type="number" min="0" max="50" value="' +
          esc(launchForm.shots) +
          '" placeholder="test default" style="width:110px"></label>' +
          evExtra(o) +
          "</details></div>");
  }
  if (k === "serve" && launchForm.sv) {
    loadAdvice();
    h = h.replace('<div id="advbox"></div>', function () {
      return '<div id="advbox">' + adviceRow(o, launchForm.sv) + "</div>";
    });
  }
  $("#startfields").innerHTML = h;
  tipify($("#startfields"));
  fillInfo();
  showSum();
  drawNodePane();
  var none =
    k === "recipe"
      ? false
      : k === "tools"
        ? (launchForm.tl.tool === "export" || launchForm.tl.tool === "judge") && !(o.runs || []).length
        : k === "sweep"
          ? !(o.recipes || []).some(function (r) {
              return r.ready;
            })
          : k === "train"
            ? !(o.recipes || []).some(function (r) {
                return r.ready;
              })
            : k === "resume"
              ? !(o.stopped || []).length
              : k === "eval"
                ? !launchForm.evalSel.length
                : k === "serve"
                  ? !launchForm.pick
                  : !(o.runs || []).length;
  $("#startcheck").disabled = $("#startgo").disabled = !o.enabled || launchForm.busy || none;
  /* a disabled button says why */
  $("#startgo").title = !o.enabled
    ? o.reason || "Starting jobs is not possible here"
    : launchForm.busy
      ? "Working …"
      : none
        ? {
            sweep: "Make a recipe first",
            train: "Make a recipe first",
            resume: "No stopped runs to resume",
            eval: "Pick a model to test first",
            serve: "Pick a model first",
            tools: "No finished training runs yet",
            register: "No finished training runs yet",
          }[k] || ""
        : "";
  if (k === "resume") loadResume();
}
function setTuningLr(t) {
  var full = t === "full";
  if (full && ["5e-5", "1e-4", "2e-4"].indexOf(launchForm.rc.lr) >= 0) launchForm.rc.lr = "1e-5";
  if (!full && ["5e-6", "1e-5", "2e-5"].indexOf(launchForm.rc.lr) >= 0) launchForm.rc.lr = "1e-4";
}
function cacheLabel(c) {
  return (
    (c.data_version
      ? c.data_version.name +
        " v" +
        c.data_version.version +
        (c.data_version.status === "changed" ? " (changed) · " : " · ")
      : "") +
    c.name +
    " · " +
    (c.model || "?") +
    " · sequence " +
    (c.seq_len || "?") +
    " · " +
    (c.rows != null ? Number(c.rows).toLocaleString() + " rows" : "")
  );
}
function modelFamily(n) {
  return String(n || "")
    .replace(/\/+$/, "")
    .split("/")
    .pop()
    .split(/-\d/)[0]
    .toLowerCase();
}
function pairedVal(r, va, caches) {
  /* the validation data that belongs with the chosen training data: its _val twin, else data
                                                     of the same model family and length; none rather than data made for another model */
  var tc = caches.filter(function (c) {
      return c.path === r.train;
    })[0],
    cand = va.filter(function (c) {
      return c.path !== r.train;
    });
  if (!tc && !r.model) return (cand[0] || {}).path || "";
  var twin = r.train && /_train\/?$/.test(r.train) ? r.train.replace(/_train(\/?)$/, "_val$1") : "";
  var hit = cand.filter(function (c) {
    return twin && c.path === twin;
  })[0];
  var fam = function (c) {
    return sameFamily(c.model, (tc && tc.model) || r.model);
  };
  hit =
    hit ||
    cand.filter(function (c) {
      return fam(c) && tc && c.seq_len && c.seq_len === tc.seq_len;
    })[0] ||
    cand.filter(fam)[0];
  return hit ? hit.path : "";
}
function sameFamily(a, b) {
  return !a || !b || modelFamily(a) === modelFamily(b);
}
function cacheOptions(list, sel, none, other, model) {
  if (model) {
    /* data made for this model's family first; the rest apart, since a different tokenizer is refused */
    var opt = function (c) {
      return (
        '<option value="' +
        esc(c.path) +
        '"' +
        (!other && c.path === sel ? " selected" : "") +
        ">" +
        esc(cacheLabel(c)) +
        "</option>"
      );
    };
    var fit = list.filter(function (c) {
        return sameFamily(c.model, model);
      }),
      rest = list.filter(function (c) {
        return !sameFamily(c.model, model);
      });
    return (
      (none
        ? '<option value="">none (no evaluation during training)</option>'
        : !sel && !other
          ? '<option value="" selected disabled>Choose the training data …</option>'
          : "") +
      (fit.length
        ? '<optgroup label="Prepared for this model\'s family">' + fit.map(opt).join("") + "</optgroup>"
        : "") +
      (rest.length ? '<optgroup label="Prepared for other models">' + rest.map(opt).join("") + "</optgroup>" : "") +
      '<option value="__other"' +
      (other ? " selected" : "") +
      ">Another folder (type its path) …</option>"
    );
  }
  var group = function (items, label) {
    return items.length
      ? '<optgroup label="' +
          label +
          '">' +
          items
            .map(function (c) {
              return (
                '<option value="' +
                esc(c.path) +
                '"' +
                (!other && c.path === sel ? " selected" : "") +
                ">" +
                esc(cacheLabel(c)) +
                "</option>"
              );
            })
            .join("") +
          "</optgroup>"
      : "";
  };
  var sh = list.filter(function (c) {
      return c.shared;
    }),
    mine = list.filter(function (c) {
      return !c.shared;
    });
  return (
    (none
      ? '<option value="">none (no evaluation during training)</option>'
      : !sel && !other
        ? '<option value="" selected disabled>Choose the training data …</option>'
        : "") +
    (sh.length && mine.length
      ? group(sh, "Shared on this cluster") + group(mine, "Yours")
      : list
          .map(function (c) {
            return (
              '<option value="' +
              esc(c.path) +
              '"' +
              (!other && c.path === sel ? " selected" : "") +
              ">" +
              esc(cacheLabel(c)) +
              "</option>"
            );
          })
          .join("")) +
    '<option value="__other"' +
    (other ? " selected" : "") +
    ">Another folder (type its path) …</option>"
  );
}
