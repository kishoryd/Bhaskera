function formData(action) {
  var f = { action: action, kind: launchForm.kind };
  if (launchForm.kind === "recipe") {
    var r = launchForm.rc;
    f.name = r.name;
    f.method = r.method;
    if (((launchForm.opts || {}).gpu_types || []).length > 1 && (launchForm.gpu || (launchForm.opts || {}).default_gpu))
      f.gpu = launchForm.gpu || launchForm.opts.default_gpu;
    f.model_kind = r.kind;
    if (r.kind === "multimodal") f.modalities = r.mods;
    f.settings = r.settings;
    if (offersExpertParallel(r) && r.ep && r.ep !== "1") f.expert_parallel = r.ep;
    if (offersContextParallel(r) && r.cp && r.cp !== "1") f.context_parallel = r.cp;
    if (r.method === "custom") {
      f.yaml = r.yaml;
      f.copy = r.copy;
    } else {
      f.model = r.model;
      f.train_cache = r.trainOther ? r.trainPath : r.train;
      if ((r.mix || []).length) {
        f.train_weight = String(r.trainWeight || "").trim();
        f.mix = r.mix.map(function (m) {
          return { path: mixPath(m), weight: String(m.weight || "").trim() };
        });
      }
      f.val_cache = r.valOther ? r.valPath : r.val;
      f.steps = r.steps;
      f.lr = r.lr;
      f.rank = r.rank;
      f.tuning = r.tuning;
      if (r.batch) f.batch_size = r.batch;
      if (r.accum) f.grad_accum = r.accum;
      if (r.every) f.save_every_steps = r.every;
      f.checkpoints = r.tuning === "full" ? true : r.ckpt !== "off";
      if (r.keep !== "") f.keep_last_n = r.keep;
      if (r.ckdir.trim()) f.checkpoint_dir = r.ckdir.trim();
      if ((r.save || "").trim()) f.save_name = r.save.trim();
      if (r.evals !== "") f.eval_steps = r.evals;
      if (r.method === "hsdp" && r.hsdp !== "") f.hsdp_shard_size = r.hsdp;
      if (r.method === "pipeline") {
        if (r.stages) f.stages = r.stages;
        if (r.micro) f.microbatches = r.micro;
      }
    }
  } else if (launchForm.kind === "sweep") {
    f.recipe = val("f-recipe");
    f.name = launchForm.sw.name;
    f.nodes = val("f-nodes");
    f.hours = val("f-hours") || launchForm.hours;
    f.mode = launchForm.sw.mode;
    if (launchForm.sw.mode === "random") f.trials = launchForm.sw.trials;
    f.params = sweepParams();
  } else if (launchForm.kind === "register") {
    f.run = val("f-run");
    f.name = val("f-name");
    f.alias = launchForm.alias;
    f.note = launchForm.note;
  } else if (launchForm.kind === "resume") {
    f.run = launchForm.run;
    f.step = launchForm.step || "";
    f.nodes = val("f-nodes");
    f.hours = val("f-hours");
    if (launchForm.resv) f.reservation = launchForm.resv;
  } else if (launchForm.kind === "train") {
    f.recipe = val("f-recipe");
    f.nodes = val("f-nodes");
    if (launchForm.gpu) f.gpu = launchForm.gpu;
    if (launchForm.part) f.partition = launchForm.part;
    if (nodeNames().length) f.nodelist = nodeNames().join(",");
    if (launchForm.resv) f.reservation = launchForm.resv;
    f.hours = val("f-hours") || launchForm.hours;
    if ($("#f-autorestart")) f.auto_restart = $("#f-autorestart").checked;
  } else if (launchForm.kind === "tools") {
    var t = launchForm.tl;
    f.kind = "tool";
    f.tool = t.tool;
    if (t.tool === "recommend") {
      f.model = val("f-tmodel");
      var tb = parseFloat(val("f-ttokens"));
      t.tokensB = val("f-ttokens");
      if (tb > 0) f.tokens = String(Math.max(1, Math.round(tb * 1e9)));
    } else if (t.tool === "export") {
      f.run = val("f-run");
      if (val("f-tname")) f.name = val("f-tname");
    } else if (t.tool === "clean") {
      f.input = val("f-tinput");
      f.format = t.format;
      f.mask_pii = $("#f-tpii").checked;
      if (val("f-tname")) f.name = val("f-tname");
    } else if (t.tool === "split") {
      f.input = val("f-tinput");
      t.val = val("f-tval");
      t.test = $("#f-ttest") ? val("f-ttest") : 0;
      t.seed = val("f-tseed");
      f.val = t.val;
      f.test = t.test;
      f.seed = t.seed;
      if (val("f-tname")) f.name = val("f-tname");
    } else {
      f.run = val("f-run");
      f.mode = t.mode;
      if (t.mode !== "code") f.judge_model = val("f-tjudge");
      if (val("f-tfile")) f.file = val("f-tfile");
      if (val("f-tlimit")) f.limit = val("f-tlimit");
    }
  } else {
    var pk =
      launchForm.kind === "eval"
        ? launchForm.evalSel[0] || ""
        : launchForm.pick === "custom"
          ? "m:" + val("f-mpath")
          : launchForm.pick || "";
    if (pk.indexOf("m:") === 0) f.model = pk.slice(2);
    else f.run = pk || val("f-run");
    f.hours = val("f-hours") || launchForm.hours || String(launchForm.opts.default_hours || 2);
    f.four_bit = !!($("#f-4bit") && $("#f-4bit").checked);
    if (launchForm.kind === "serve" && $("#f-ckpt") && $("#f-ckpt").value)
      f.checkpoint = parseInt($("#f-ckpt").value, 10);
    if (launchForm.kind === "serve" && launchForm.sv) {
      var sv = launchForm.sv;
      f.engine = sv.engine || "ray";
      if (launchForm.shareOn && (sv.share || "").trim()) f.share = sv.share.trim();
      if (sv.restart) f.auto_restart = true;
      if (f.engine === "vllm") {
        if (!(parseInt(sv.nodes, 10) > 1)) {
          if (sv.spec) f.speculative = sv.spec === true ? "ngram" : sv.spec;
          if (sv.cpu) f.cpu_cache = true;
        }
        if (sv.apart === false) f.mix_thinking = true;
      }
      f.four_bit = !!sv.four;
      if (f.engine === "vllm" && sv.fp8 && !sv.four) f.fp8 = true;
      if (parseInt(sv.nodes, 10) > 1) f.nodes = sv.nodes;
      if (f.engine === "vllm" && parseInt(sv.nodes, 10) > 1 && sv.spread === "copies") f.spread = true;
      if (f.engine !== "auto" && (sv.gpus || sv.tp)) {
        var gp = gpuPlan(launchForm.opts, sv);
        f.gpus = gp.g;
        if (!gp.split && gp.per > 1) f.tensor_parallel = gp.per;
      }
      if (sv.dtype && sv.dtype !== "bfloat16") f.dtype = sv.dtype;
      if (sv.ctx) f.context_len = sv.ctx;
      if (sv.cap) f.max_answer = sv.cap;
      if (sv.users) f.users = sv.users;
      if (sv.trust) f.trust_remote_code = true;
    }
    if (launchForm.kind === "eval") {
      f.tasks = tasksValue();
      f.limit = launchForm.limitOwn ? String(launchForm.limitOwn) : launchForm.quick ? "200" : "";
      f.samples = $("#f-samples").checked;
      f.skip_base = $("#f-skipbase").checked;
      if ($("#f-shots").value.trim() !== "") f.num_fewshot = $("#f-shots").value.trim();
      var X = launchForm.evx || {};
      if (X.bs) f.batch_size = X.bs;
      if (X.dt && X.dt !== "bfloat16") f.dtype = X.dt;
      if (parseInt(X.gp, 10) > 1) f.gpus = X.gp;
      if (X.td) f.tasks_dir = X.td;
      if (parseInt(X.nd, 10) > 1) f.nodes = X.nd;
    }
    if (launchForm.kind === "eval" || launchForm.kind === "serve") {
      if (launchForm.gpu) f.gpu = launchForm.gpu;
      if (launchForm.part) f.partition = launchForm.part;
      if (nodeNames().length) f.nodelist = nodeNames().join(",");
      if (launchForm.resv) f.reservation = launchForm.resv;
    }
  }
  return f;
}
function showResult(cls, title, body, cmd) {
  var o = $("#startout");
  o.hidden = false;
  o.className = "result " + cls;
  o.innerHTML =
    "<b>" +
    esc(title) +
    "</b>" +
    (body ? "\n" + esc(body) : "") +
    (cmd ? cmdLine(cmd, "The same from a terminal") : "");
  o.scrollIntoView({ block: "nearest" });
}
/* The shell line behind an action, to copy into a terminal or a script. */
function cmdLine(cmd, label) {
  return (
    '<div class="cmdl">' +
    (label ? '<span class="cmdh">' + esc(label) + "</span>" : "") +
    "<code>" +
    esc(cmd) +
    '</code><button type="button" class="btn small ghost" data-copycmd="' +
    esc(cmd) +
    '">Copy</button></div>'
  );
}
document.addEventListener("click", function (e) {
  var b = e.target.closest && e.target.closest("[data-copycmd]");
  if (b) {
    copyText(b.getAttribute("data-copycmd"), "Command copied.", b);
  }
});
function toast(msg, o) {
  o = o || {};
  var t = $("#toast");
  t.textContent = msg;
  if (o.check) {
    t.innerHTML =
      '<svg class="tcheck" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="10"/><path d="M7.2 12.4l3.2 3.2 6.4-6.6"/></svg><span></span>';
    t.lastChild.textContent = msg;
  }
  t.hidden = false;
  t.classList.toggle("busy", !!o.busy);
  clearTimeout(toast.t);
  clearInterval(toast.tick);
  if (!o.sticky)
    toast.t = setTimeout(function () {
      t.hidden = true;
      t.classList.remove("busy");
    }, o.ms || 6000);
}
/* A message that stays, with a spinner and the seconds so far, until done() replaces it: the person always sees that something is happening. */
function busyToast(text) {
  var t0 = Date.now(),
    iv = null,
    show = function () {
      var s = Math.round((Date.now() - t0) / 1000);
      toast.tick = null;
      toast((typeof text === "function" ? text(s) : text) + (s >= 1 ? " · " + s + " s" : ""), {
        sticky: true,
        busy: true,
      });
      toast.tick = iv;
    }; /* toast() stops the running timer: hide ours from it while redrawing */
  show();
  iv = setInterval(show, 1000);
  toast.tick = iv;
  return function () {
    clearInterval(iv);
  };
}
/* The first required field still empty in the open form, as [message, id of the box to focus]; null when all are filled. */
function missingField() {
  var k = launchForm.kind,
    r = launchForm.rc,
    t = launchForm.tl,
    v = function (id) {
      var e = $("#" + id);
      return e ? e.value.trim() : "";
    };
  if (k === "recipe" && r.prepOnly) {
    if (!(r.pname || "").trim()) return ["Give the prepared data a name.", "f-rpname"];
    if (!r.kind) return ["Choose the kind of model.", ""];
    if (!r.model) return ["Choose the model whose tokenizer to use.", r.modelOther ? "f-rmodel" : "f-rmodelsel"];
    if (!r.raw.train) return ["Give the training file.", "f-rawtrain"];
    if (r.kind === "multimodal" && !r.mods.length)
      return ["Choose what the data holds besides text: image, video or audio.", ""];
    if (!r.raw.format) return ["Choose the format of your file.", ""];
    return null;
  }
  if (k === "recipe") {
    if (!r.name) return ["Give the recipe a name.", "f-rname"];
    if (r.method === "custom") return r.yaml.trim() || r.base ? null : ["Load a recipe or write its YAML.", "f-ryaml"];
    if (!r.model) return ["Choose the base model.", r.modelOther ? "f-rmodel" : "f-rmodelsel"];
    if (r.kind === "multimodal" && !r.mods.length)
      return ["Choose what the data holds besides text: image, video or audio.", ""];
    if (!r.method) return ["Choose a method.", ""];
    if (!(r.trainOther ? r.trainPath : r.train))
      return ["Choose the training data.", r.trainOther ? "f-rtrain-path" : "f-rtrain"];
    if ((r.mix || []).length) {
      var say = mixSay(r);
      if (!/^(Every row|The model learns)/.test(say))
        return [
          say,
          r.mix
            .map(function (m, i) {
              return mixPath(m) ? "" : (m.other ? "f-mixp" : "f-mix") + i;
            })
            .filter(Boolean)[0] || "f-mixw",
        ];
    }
    return null;
  }
  if (k === "train" || k === "sweep") {
    if (!v("f-recipe")) return ["Choose a recipe.", "f-recipe"];
    if (k === "sweep") {
      if (!launchForm.sw.name.trim()) return ["Give the sweep a name.", "f-swname"];
      if (
        !launchForm.sw.rows.some(function (x) {
          return x.k.trim() && x.v.trim();
        })
      )
        return ["Add at least one option to try, with its values.", ""];
    }
    return null;
  }
  if (k === "register") {
    if (!v("f-run")) return ["Choose a trained model.", "f-runsel"];
    if (!v("f-name")) return ["Give the registry name.", "f-name"];
    return null;
  }
  if (k === "resume") return launchForm.run ? null : ["Choose a stopped run.", "f-runsel"];
  if (k === "eval") {
    if (!launchForm.evalSel.length) return ["Choose a model to benchmark.", "f-runadd"];
    if (!tasksValue()) return ["Choose at least one test.", ""];
    return null;
  }
  if (k === "serve") {
    if (!launchForm.pick) return ["Choose a model.", "f-pick"];
    if (launchForm.pick === "custom" && !v("f-mpath")) return ["Give the model folder.", "f-mpath"];
    if (launchForm.shareOn && !((launchForm.sv || {}).share || "").trim())
      return ["Give the name people will use for this model.", "f-share"];
    if (launchForm.shareOn && (launchForm.serveMore || []).length)
      return ["Share one model at a time: each model needs its own name.", "f-share"];
    return null;
  }
  if (k === "tools") {
    if (t.tool === "recommend") return v("f-tmodel") ? null : ["Give a model.", "f-tmodel"];
    if (t.tool === "export") return v("f-run") ? null : ["Choose a trained model.", "f-runsel"];
    if (t.tool === "clean" || t.tool === "split") {
      if (!v("f-tinput") && !t.input) return ["Choose the data.", "f-tinput"];
      if (t.tool === "clean" && !t.format) return ["Choose the layout of the data.", ""];
      return null;
    }
    if (!v("f-run")) return ["Choose a trained model.", "f-runsel"];
    if (!t.mode) return ["Choose what to do.", ""];
    if (t.mode !== "code" && !v("f-tjudge")) return ["Choose a judge model.", "f-tjudge"];
  }
  return null;
}
function blockMissing() {
  var m = missingField();
  if (!m) return false;
  showResult("bad", "Not filled in yet", m[0]);
  var e = m[1] && $("#" + m[1]);
  if (e && !e.hidden) e.focus();
  return true;
}
function send(action) {
  if (launchForm.busy) return;
  if (blockMissing()) return;
  if (launchForm.kind === "eval" && launchForm.evalSel.length > 1) {
    sendEvalMany(action);
    return;
  }
  if (launchForm.kind === "serve" && ((launchForm.serveMore || []).length || serverCount() > 1)) {
    sendServeMany(action);
    return;
  }
  var f = formData(action);
  if (
    action === "start" &&
    (launchForm.kind === "train" || launchForm.kind === "resume" || launchForm.kind === "sweep") &&
    !launchForm.confirm
  ) {
    launchForm.confirm = true;
    var g = launchForm.opts.gpus_per_node,
      n = parseInt(f.nodes, 10) || 0;
    $("#startgo").textContent =
      launchForm.kind === "sweep"
        ? "Yes, queue " + sweepCount() + " jobs of " + n + (n === 1 ? " node" : " nodes")
        : "Yes, start on " + n + (n === 1 ? " node" : " nodes") + (g ? " (" + n * g + " GPUs)" : "");
    $("#startgo").classList.add("confirm");
    setTimeout(function () {
      if (launchForm.confirm) {
        launchForm.confirm = false;
        $("#startgo").textContent = goLabel(launchForm.kind);
        $("#startgo").classList.remove("confirm");
      }
    }, 6000);
    return;
  }
  launchForm.confirm = false;
  $("#startgo").textContent = goLabel(launchForm.kind);
  $("#startgo").classList.remove("confirm");
  launchForm.busy = true;
  $("#startcheck").disabled = $("#startgo").disabled = true;
  var t0 = Date.now(),
    what =
      action === "check"
        ? launchForm.kind === "recipe"
          ? "Writing the recipe preview"
          : "Checking: the recipe, the model's tokenizer, the data and the partition limits"
        : "Sending to Slurm";
  var tick = function () {
    if (!launchForm.busy) return;
    var s = Math.round((Date.now() - t0) / 1000);
    showResult("busy", what + " …" + (s >= 1 ? " " + s + " s" : ""), "");
  };
  tick();
  var tickTimer = setInterval(tick, 1000);
  api("api/launch", {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Requested-With": "bhaskera" },
    body: JSON.stringify(f),
  })
    .then(function (r) {
      clearInterval(tickTimer);
      if (r.j.error) {
        showResult("bad", "Not started", r.j.error);
        return;
      }
      if (r.j.pending) {
        followStart(
          r.j.pending,
          launchForm.kind === "train"
            ? "Training"
            : launchForm.kind === "serve"
              ? "Endpoint"
              : launchForm.kind === "resume"
                ? "Resumed run"
                : launchForm.kind === "tools"
                  ? { export: "Export", clean: "Cleaning", split: "Splitting", judge: "Judging" }[launchForm.tl.tool] ||
                    "Tool"
                  : "Benchmark",
        );
        $("#startbox").close();
        return;
      }
      if (r.j.dry && launchForm.kind === "recipe") {
        showResult("ok", "This is the recipe that would be written. Nothing was saved yet.", r.j.output);
        return;
      }
      if (r.j.ok && launchForm.kind === "recipe") {
        launchForm.recipe = r.j.recipe;
        (launchForm.flow = launchForm.flow || {}).recipe = r.j.recipe;
        toast("Saved the recipe " + r.j.recipe + ". Next: choose how many nodes and press Start to train it.");
        startGo("train", true);
        launchForm.step = 0;
        api("api/launch", { headers: { "X-Requested-With": "bhaskera" } }).then(function (o) {
          launchForm.opts = o.j;
          renderStart();
        });
        return;
      }
      if (launchForm.kind === "tools" && launchForm.tl.tool === "recommend") {
        showResult(r.j.ok ? "ok" : "bad", r.j.ok ? "Recommended setup" : "Could not recommend", r.j.output);
        return;
      }
      if (r.j.dry) {
        showResult(
          r.j.ok ? "ok" : "bad",
          r.j.ok ? "Everything checks out. Nothing was submitted." : "A check failed. Nothing was submitted.",
          r.j.output,
          r.j.command,
        );
        return;
      }
      if (launchForm.kind === "sweep" && !r.j.dry) {
        var js = r.j.jobs || [];
        if (r.j.ok && r.j.output.indexOf("waiting for room") < 0) {
          toast(
            "Sweep queued: " +
              js.length +
              " jobs (#" +
              js.join(", #") +
              "). The runs appear under Training runs; compare them there.",
            { check: true },
          );
          $("#startbox").close();
          refresh();
          return;
        }
        showResult(
          r.j.ok ? "ok" : "bad",
          js.length ? "Queued " + js.length + " of the trials" : "Not submitted",
          r.j.output,
        );
        refresh();
        return;
      }
      if (r.j.ok && launchForm.kind === "register") {
        toast(r.j.output.split("\n")[0] + ". It is listed under Models.");
        $("#startbox").close();
        loadModels();
        return;
      }
      if (r.j.ok) {
        var what =
          launchForm.kind === "train"
            ? "Training"
            : launchForm.kind === "serve"
              ? "Endpoint"
              : launchForm.kind === "resume"
                ? "Resumed run"
                : launchForm.kind === "tools"
                  ? { export: "Export", clean: "Cleaning", split: "Splitting", judge: "Judging" }[launchForm.tl.tool] ||
                    "Tool"
                  : "Benchmark";
        toast(what + " submitted as job #" + r.j.job + (launchForm.kind === "serve" ? startedSay() : "."));
        $("#startbox").close();
        refresh();
        setTimeout(function () {
          var c = document.querySelector('[data-job-card="' + r.j.job + '"]');
          if (c) {
            c.scrollIntoView({ block: "center", behavior: "smooth" });
            c.classList.add("flash");
          }
        }, 1500);
      } else showResult("bad", "Not submitted", r.j.output);
    })
    .catch(function () {
      clearInterval(tickTimer);
      showResult("bad", "Not started", "The page could not reach the hub.");
    })
    .then(function () {
      clearInterval(tickTimer);
      launchForm.busy = false;
      if (launchForm.opts) $("#startcheck").disabled = $("#startgo").disabled = !launchForm.opts.enabled;
    });
}
/* A start is answered at once; submit.sh finishes in the background and this follows it, so the page never waits on the login node. */
function followStart(token, what) {
  var stop = busyToast(function (s) {
    return what + ": " + (s < 4 ? "checking the recipe and the limits" : "handing the job to Slurm");
  });
  var tries = 0;
  var look = function () {
    api("api/launch?pending=" + encodeURIComponent(token), { headers: { "X-Requested-With": "bhaskera" } })
      .then(function (r) {
        var j = r.j || {};
        if (!j.done) {
          if (++tries < 400) setTimeout(look, tries < 20 ? 1000 : 3000);
          else {
            stop();
            toast(what + ": still not answered; look under Jobs in a minute.", { ms: 10000 });
          }
          return;
        }
        stop();
        if (j.ok && j.job) {
          toast(what + " submitted as job #" + j.job + (what === "Endpoint" ? startedSay() : "."), {
            ms: 4000,
            check: true,
          });
          refresh();
          setTimeout(function () {
            var c = document.querySelector('[data-job-card="' + j.job + '"]');
            if (c) {
              c.scrollIntoView({ block: "center", behavior: "smooth" });
              c.classList.add("flash");
            }
          }, 1500);
        } else {
          toast(what + " was not submitted: the reason is in the form.", { ms: 8000 });
          openStart(launchForm.kind);
          setTimeout(function () {
            showResult("bad", what + " was not submitted", j.output || "", j.command);
          }, 300);
        }
      })
      .catch(function () {
        if (++tries < 400) setTimeout(look, 3000);
        else stop();
      });
  };
  setTimeout(look, 600);
}
function addOwnTest() {
  var o = launchForm.own,
    f = {
      kind: "evaltask",
      action: "start",
      name: o.name,
      data: o.data,
      question_field: o.q || "question",
      answer_field: o.a || "answer",
      test_kind: o.kind || "qa",
    };
  showResult("", "Writing the test …", "");
  api("api/launch", {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Requested-With": "bhaskera" },
    body: JSON.stringify(f),
  })
    .then(function (x) {
      if (x.j.error) {
        showResult("bad", "Not added", x.j.error);
        return;
      }
      if (!x.j.ok) {
        showResult("bad", "Not added", x.j.output);
        return;
      }
      launchForm.tasks[o.name] = 1;
      launchForm.own = { name: "", data: "", q: "question", a: "answer" };
      api("api/launch", { headers: { "X-Requested-With": "bhaskera" } }).then(function (r) {
        launchForm.opts = r.j;
        renderStart();
        toast("Added the test " + o.name + " and ticked it.");
      });
    })
    .catch(function () {
      showResult("bad", "Not added", "The page could not reach the hub.");
    });
}
function sendServeMany(action) {
  var first = formData(action),
    ids = [first.model ? "m:" + first.model : first.run].concat(launchForm.serveMore || []),
    jobs = [],
    notes = [],
    bad = false,
    same = serverCount();
  while (ids.length < same) ids.push(ids[0]);
  launchForm.busy = true;
  $("#startcheck").disabled = $("#startgo").disabled = true;
  showResult("", action === "check" ? "Checking …" : "Starting " + ids.length + " endpoints …", "");
  var step = function (i) {
    if (i >= ids.length) return Promise.resolve();
    var f = Object.assign({}, first);
    if (i > 0 && same < 2) {
      delete f.run;
      delete f.model;
      delete f.checkpoint;
      if (ids[i].indexOf("m:") === 0) f.model = ids[i].slice(2);
      else f.run = ids[i];
    }
    return api("api/launch", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Requested-With": "bhaskera" },
      body: JSON.stringify(f),
    })
      .then(function (r) {
        var nm = same > 1 ? "Server " + (i + 1) : pickName(ids[i]);
        if (r.j.error) {
          bad = true;
          notes.push(nm + ": " + r.j.error);
          return;
        }
        if (r.j.ok && !r.j.dry) jobs.push(r.j.job);
        if (!r.j.ok) bad = true;
        notes.push(nm + ": " + (r.j.ok ? (r.j.dry ? "checks out" : "job #" + r.j.job) : "not started"));
        if (!r.j.ok && r.j.output) notes.push("  " + r.j.output.split("\n").slice(-2).join(" "));
      })
      .then(function () {
        return new Promise(function (res) {
          setTimeout(res, 2200);
        });
      })
      .then(function () {
        return step(i + 1);
      });
  };
  step(0)
    .then(function () {
      if (action === "check")
        showResult(
          bad ? "bad" : "ok",
          "Checked " + ids.length + (same > 1 ? " servers" : " models") + ". Nothing was started.",
          notes.join("\n"),
        );
      else if (jobs.length === ids.length) {
        launchForm.serveMore = [];
        toast(
          same > 1
            ? jobs.length + " servers started under the name " + first.share + "."
            : jobs.length + " endpoints started. When they are ready, ask one question and compare the answers here.",
          { check: true },
        );
        $("#startbox").close();
        refresh();
      } else showResult("bad", jobs.length + " of " + ids.length + " started", notes.join("\n"));
    })
    .catch(function () {
      showResult("bad", "Not started", "The page could not reach the hub.");
    })
    .then(function () {
      launchForm.busy = false;
      if (launchForm.opts) $("#startcheck").disabled = $("#startgo").disabled = !launchForm.opts.enabled;
    });
}
function sendEvalMany(action) {
  var runs = launchForm.evalSel.slice(),
    base = formData(action),
    jobs = [],
    notes = [];
  launchForm.busy = true;
  $("#startcheck").disabled = $("#startgo").disabled = true;
  showResult("", action === "check" ? "Checking …" : "Submitting " + runs.length + " jobs …", "");
  var step = function (i) {
    if (i >= runs.length) return Promise.resolve();
    var f = Object.assign({}, base);
    delete f.run;
    delete f.model;
    if (runs[i].indexOf("m:") === 0) {
      f.model = runs[i].slice(2);
      delete f.skip_base;
    } else f.run = runs[i];
    return api("api/launch", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Requested-With": "bhaskera" },
      body: JSON.stringify(f),
    })
      .then(function (r) {
        var nm = pickName(runs[i]);
        if (r.j.error) {
          notes.push(nm + ": " + r.j.error);
          return;
        }
        if (r.j.ok && !r.j.dry) jobs.push(r.j.job);
        notes.push(nm + ": " + (r.j.ok ? (r.j.dry ? "checks out" : "job #" + r.j.job) : "not submitted"));
        if (!r.j.ok && r.j.output) notes.push("  " + r.j.output.split("\n").slice(-2).join(" "));
      })
      .then(function () {
        return new Promise(function (res) {
          setTimeout(res, 2200);
        });
      })
      .then(function () {
        return step(i + 1);
      });
  };
  step(0)
    .then(function () {
      if (action === "check")
        showResult(
          notes.some(function (n) {
            return /not submitted|^[^:]+: [A-Z]/.test(n) && !/checks out/.test(n);
          })
            ? "bad"
            : "ok",
          "Checked " + runs.length + " models. Nothing was submitted.",
          notes.join("\n"),
        );
      else if (jobs.length === runs.length) {
        toast(jobs.length + " benchmark jobs submitted. Compare them on this page when they finish.", { check: true });
        $("#startbox").close();
        refresh();
      } else showResult("bad", jobs.length + " of " + runs.length + " submitted", notes.join("\n"));
    })
    .catch(function () {
      showResult("bad", "Not started", "The page could not reach the hub.");
    })
    .then(function () {
      launchForm.busy = false;
      if (launchForm.opts) $("#startcheck").disabled = $("#startgo").disabled = !launchForm.opts.enabled;
    });
}
function loadBase() {
  var base = val("f-rbase");
  if (!base) {
    showResult("bad", "Pick something to start from", "");
    return;
  }
  api("api/launch", {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Requested-With": "bhaskera" },
    body: JSON.stringify({ kind: "recipe", action: "show", base: base }),
  }).then(function (x) {
    if (x.j.error) {
      showResult("bad", "Could not load it", x.j.error);
      return;
    }
    launchForm.rc.yaml = x.j.output;
    launchForm.rc.base = base;
    launchForm.rc.copy = true;
    $("#startout").hidden = true;
    renderStart();
  });
}
