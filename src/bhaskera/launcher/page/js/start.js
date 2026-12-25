/* ---- start a job ---- */
var launchForm = {
  opts: null,
  kind: "train",
  run: "",
  note: "",
  evalSel: [],
  own: { name: "", data: "", q: "question", a: "answer", kind: "qa" },
  shots: "",
  skipBase: false,
  rinfo: null,
  step: 0,
  regname: "",
  alias: "",
  rc: {
    name: "",
    save: "",
    ep: "",
    cp: "",
    kind: "",
    mods: [],
    model: "",
    method: "",
    train: "",
    val: "",
    steps: "300",
    lr: "1e-4",
    rank: "16",
    batch: "",
    accum: "",
    every: "",
    ckpt: "on",
    keep: "",
    ckdir: "",
    tuning: "lora",
    evals: "",
    hsdp: "",
    stages: "",
    micro: "",
    yaml: "",
    copy: false,
    base: "",
    settings: {},
    open: {},
    raw: { train: "", val: "", format: "", seq: "", media: "" },
    modelOther: false,
    dataMode: "",
    trainOther: false,
    valOther: false,
    trainPath: "",
    valPath: "",
  },
  nodes: 2,
  hours: "",
  tasks: {},
  quick: true,
  confirm: false,
  busy: false,
  sw: { name: "", mode: "grid", trials: "6", rows: [{ k: "", v: "" }] },
  tl: { tool: "recommend", mode: "", format: "", pii: true },
  autoRestart: true,
};
var COMMON_TASKS = ["arc_easy", "hellaswag", "winogrande", "mmlu", "gsm8k", "truthfulqa_mc2"];
/* Indian-language tests that ship with lm-eval: [Belebele and Global PIQA code, Global MMLU code, name] */
var IN_LANGS = [
  ["hin_Deva", "hi", "Hindi"],
  ["ben_Beng", "bn", "Bengali"],
  ["tel_Telu", "te", "Telugu"],
  ["tam_Taml", "", "Tamil"],
  ["kan_Knda", "", "Kannada"],
  ["mal_Mlym", "", "Malayalam"],
  ["mar_Deva", "", "Marathi"],
  ["guj_Gujr", "", "Gujarati"],
  ["pan_Guru", "", "Punjabi"],
  ["ory_Orya", "", "Odia"],
  ["asm_Beng", "", "Assamese"],
  ["urd_Arab", "", "Urdu"],
];
function langTests(code) {
  var l =
    IN_LANGS.filter(function (x) {
      return x[0] === code;
    })[0] || IN_LANGS[0];
  return [
    ["belebele_" + l[0], "Belebele", "reading"],
    ["global_piqa_nonparallel_cloze_" + l[0].toLowerCase(), "Global PIQA", "everyday sense"],
  ]
    .concat(l[1] ? [["global_mmlu_full_" + l[1], "Global MMLU", "knowledge"]] : [])
    .concat([["indicparam", "IndicParam", "less-resourced Indian languages"]]);
}
function langChips() {
  var code = launchForm.lang || IN_LANGS[0][0],
    here = langTests(code),
    names = here.map(function (x) {
      return x[0];
    }),
    other = Object.keys(launchForm.tasks).filter(function (t) {
      return launchForm.tasks[t] && names.indexOf(t) < 0 && /^(belebele_|global_piqa_|global_mmlu_)/.test(t);
    });
  return (
    '<div class="chips" style="margin-top:8px;align-items:center"><select id="f-lang" aria-label="Language of the Indian-language tests" style="width:auto">' +
    IN_LANGS.map(function (l) {
      return '<option value="' + l[0] + '"' + (l[0] === code ? " selected" : "") + ">" + l[2] + "</option>";
    }).join("") +
    "</select>" +
    here
      .map(function (x) {
        return chip(
          x[1],
          !!launchForm.tasks[x[0]],
          'data-t="' + esc(x[0]) + '" title="' + esc(x[0] + ": " + x[2]) + '"',
        );
      })
      .join("") +
    other
      .map(function (t) {
        return chip(t, true, 'data-t="' + esc(t) + '"');
      })
      .join("") +
    "</div>"
  );
}
function api(path, opts) {
  return fetch(path, opts).then(function (r) {
    return r.json().then(function (j) {
      return { ok: r.ok, j: j };
    });
  });
}
function gpuType() {
  var o = launchForm.opts || {},
    ts = o.gpu_types || [],
    k = launchForm.gpu || o.default_gpu || "";
  return (
    ts.filter(function (t) {
      return t.name === k;
    })[0] || null
  );
}
function gpuParts() {
  var t = gpuType();
  return t && t.partitions && t.partitions.length ? t.partitions : (launchForm.opts || {}).partitions || [];
}
function planFor(n) {
  var rules = gpuParts()
    .slice()
    .sort(function (a, b) {
      return a.max_nodes - b.max_nodes;
    });
  for (var i = 0; i < rules.length; i++) {
    if (n <= rules[i].max_nodes) return rules[i];
  }
  return null;
}
function slotsFor(part) {
  var p = ((state && state.partitions) || []).filter(function (x) {
    return x.partition === part;
  })[0];
  if (!p || p.max_submitted == null) return null;
  return {
    free: Math.max(0, p.max_submitted - p.submitted),
    max: p.max_submitted,
    run: p.max_running != null ? Math.max(0, p.max_running - p.running) : null,
    runMax: p.max_running,
  };
}
/* "1 of 2 can run now · 3 of 4 job slots free". A full running limit only queues the job; a full submit limit refuses it. */
function slotBits(sl, ne, bits) {
  var q = false;
  if (sl.run != null) {
    bits.push(sl.run + " of " + sl.runMax + " can run now");
    if (sl.run < ne) q = true;
  }
  bits.push(sl.free + " of " + sl.max + " job slots free");
  return { refuse: sl.free < ne, queue: q };
}
function slotSay(r) {
  return !r
    ? ""
    : r.refuse
      ? "  ·  no free slot: the job is refused until one of yours ends"
      : r.queue
        ? "  ·  your other jobs use every running slot here: this one waits in the queue until one ends, or pick another partition"
        : "";
}
function val(id) {
  var e = $("#" + id);
  return e ? e.value.trim() : "";
}
function testChips(o) {
  var own = (o.own_tests || []).filter(function (t) {
      return COMMON_TASKS.indexOf(t) < 0;
    }),
    FEW = 6,
    show = own,
    rest = 0;
  if (!launchForm.allTests && own.length > FEW) {
    var on = own.filter(function (t) {
        return launchForm.tasks[t];
      }),
      off = own.filter(function (t) {
        return !launchForm.tasks[t];
      });
    show = on.concat(off.slice(0, Math.max(0, FEW - on.length)));
    rest = own.length - show.length;
  }
  var h = COMMON_TASKS.concat(show)
    .map(function (t) {
      return chip(t, !!launchForm.tasks[t], 'data-t="' + esc(t) + '"');
    })
    .join("");
  if (rest > 0) h += '<button type="button" class="chipb" data-alltests="1">+' + rest + " more</button>";
  else if (launchForm.allTests && own.length > FEW)
    h += '<button type="button" class="chipb" data-alltests="0">Show fewer</button>';
  return h;
}
function chip(label, on, attr) {
  return (
    '<button type="button" class="chipb" ' +
    attr +
    ' aria-pressed="' +
    (on ? "true" : "false") +
    '">' +
    esc(label) +
    "</button>"
  );
}
function recipeName(f) {
  return f.replace(/\.ya?ml$/, "");
}
function runInfo(id) {
  return (
    ((state && state.runs) || []).filter(function (r) {
      return r.run_id === id;
    })[0] || {}
  );
}
function checkpointRow() {
  var r = (launchForm.opts.runs || []).filter(function (x) {
      return x.run_id === launchForm.run;
    })[0],
    steps = (r && r.steps) || [];
  if (launchForm.ckptFor !== launchForm.run) {
    launchForm.ckpt = "";
    launchForm.ckptFor = launchForm.run;
  }
  if (!steps.length)
    return '<div class="srow"><label class="lbl">Checkpoint</label><div class="sub">The final model. This run kept no step checkpoints to choose from.</div></div>';
  return (
    '<div class="srow"><label class="lbl">Checkpoint</label><select id="f-ckpt" class="runsel" aria-label="Which checkpoint to serve"><option value="">Final model (end of training)</option>' +
    steps
      .slice()
      .reverse()
      .map(function (n) {
        return (
          '<option value="' +
          n +
          '"' +
          (String(launchForm.ckpt) === String(n) ? " selected" : "") +
          ">Step " +
          n.toLocaleString() +
          "</option>"
        );
      })
      .join("") +
    "</select>" +
    '<div class="sub">Leave it on the final model unless you want an earlier stage of the training: for example a step before the evaluation loss started rising, or to chat with two steps of one run side by side. An earlier step is turned into an adapter on the node first (a minute or so).</div></div>'
  );
}
function runList() {
  var ok = {};
  (launchForm.opts.runs || []).forEach(function (r) {
    ok[r.run_id] = 1;
  });
  var rs = ((state && state.runs) || []).filter(function (r) {
      return ok[r.run_id];
    }),
    multi = launchForm.kind === "eval";
  if (!rs.length) return '<div class="sub">No finished run has a saved adapter yet.</div>';
  if (launchForm.run && !ok[launchForm.run]) launchForm.run = "";
  launchForm.evalSel = launchForm.evalSel.filter(function (id) {
    return ok[id];
  });
  var on = function (id) {
    return multi ? launchForm.evalSel.indexOf(id) >= 0 : id === launchForm.run;
  };
  var label = function (r) {
    return (
      r.name +
      " · " +
      ago(r.started) +
      (r.eval_loss != null ? " · eval loss " + formatNumber(r.eval_loss, 3) : "") +
      (r.lm_eval && Object.keys(r.lm_eval).length ? " · benchmarked" : "")
    );
  };
  var refs = [];
  (launchForm.opts.models || []).forEach(function (m) {
    (m.refs || []).forEach(function (x) {
      if (ok[x.run_id]) refs.push({ ref: x.ref, run: x.run_id, aliases: x.aliases || [], name: m.name });
    });
  });
  var regOpts =
    launchForm.kind !== "register" && refs.length
      ? '<optgroup label="Registered models">' +
        refs
          .map(function (x) {
            return (
              '<option value="' +
              esc(x.run) +
              '" data-reg="1">' +
              esc(x.ref + (x.aliases.length ? " @" + x.aliases.join(" @") : "")) +
              "</option>"
            );
          })
          .join("") +
        "</optgroup>"
      : "";
  var h;
  if (!multi) {
    h =
      '<select id="f-runsel" class="runsel" aria-label="Trained model">' +
      (launchForm.run ? "" : '<option value="" selected disabled>Choose a trained model …</option>') +
      rs
        .map(function (r) {
          return (
            '<option value="' +
            esc(r.run_id) +
            '"' +
            (r.run_id === launchForm.run ? " selected" : "") +
            ">" +
            esc(label(r)) +
            "</option>"
          );
        })
        .join("") +
      regOpts +
      "</select>";
  } else {
    var name = function (id) {
      var r = rs.filter(function (x) {
        return x.run_id === id;
      })[0];
      return r ? r.name : id;
    };
    h =
      '<div class="chips">' +
      launchForm.evalSel
        .map(function (id) {
          return chip(name(id) + (launchForm.evalSel.length > 1 ? " ×" : ""), true, 'data-run="' + esc(id) + '"');
        })
        .join("") +
      "</div>" +
      '<select id="f-runadd" class="runsel" style="margin-top:6px" aria-label="Add a model to compare"><option value="">Add a model to compare …</option>' +
      rs
        .filter(function (r) {
          return launchForm.evalSel.indexOf(r.run_id) < 0;
        })
        .map(function (r) {
          return '<option value="' + esc(r.run_id) + '">' + esc(label(r)) + "</option>";
        })
        .join("") +
      regOpts +
      "</select>";
  }
  if (multi)
    h +=
      '<div class="sub" style="margin-top:8px">' +
      (launchForm.evalSel.length > 1
        ? launchForm.evalSel.length +
          " models chosen: one benchmark job each, then put them side by side under Compare models."
        : "Choose more than one to compare models: each gets its own job.") +
      "</div>";
  return h + '<input type="hidden" id="f-run" value="' + esc(launchForm.run) + '">';
}
