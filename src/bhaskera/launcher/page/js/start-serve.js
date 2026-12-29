/* One list of every model the job can use: runs you trained (with a saved adapter), registered versions, the base models shared on the
   cluster or downloaded, and any model folder of your own. A run is its run id; any other model is "m:" and its folder. */
function pickName(id) {
  if (id.indexOf("m:") === 0) {
    var path = id.slice(2),
      m = ((launchForm.opts && launchForm.opts.model_catalog) || []).filter(function (x) {
        return x.path === path;
      })[0];
    return m ? m.name : path.split("/").filter(Boolean).pop() || path;
  }
  var r = runInfo(id);
  return r.name || id.slice(0, 8);
}
function pickOptions(k, cat, skip) {
  var ok = {};
  (launchForm.opts.runs || []).forEach(function (r) {
    ok[r.run_id] = 1;
  });
  var rs = ((state && state.runs) || []).filter(function (r) {
    return ok[r.run_id] && skip.indexOf(r.run_id) < 0;
  });
  var refs = [];
  (launchForm.opts.models || []).forEach(function (m) {
    (m.refs || []).forEach(function (x) {
      if (ok[x.run_id]) refs.push({ ref: x.ref, run: x.run_id, aliases: x.aliases || [] });
    });
  });
  var g = function (label, items) {
    return items.length ? '<optgroup label="' + esc(label) + '">' + items.join("") + "</optgroup>" : "";
  };
  return {
    ok: ok,
    first: (rs[0] && rs[0].run_id) || (cat[0] && "m:" + cat[0].path) || "",
    html:
      g(
        "Trained by you",
        rs.map(function (r) {
          return (
            '<option value="' +
            esc(r.run_id) +
            '">' +
            esc(
              r.name +
                " · " +
                ago(r.started) +
                (r.eval_loss != null ? " · eval loss " + formatNumber(r.eval_loss, 3) : ""),
            ) +
            "</option>"
          );
        }),
      ) +
      g(
        "Registered models",
        refs
          .filter(function (x) {
            return skip.indexOf(x.run) < 0;
          })
          .map(function (x) {
            return (
              '<option value="' +
              esc(x.run) +
              '">' +
              esc(x.ref + (x.aliases.length ? " @" + x.aliases.join(" @") : "")) +
              "</option>"
            );
          }),
      ) +
      g(
        "Base models",
        cat
          .filter(function (m) {
            return skip.indexOf("m:" + m.path) < 0;
          })
          .map(function (m) {
            return (
              '<option value="m:' +
              esc(m.path) +
              '">' +
              esc(m.name + " · " + (m.kind || "text") + (m.size_gb ? " · " + m.size_gb + " GB" : "")) +
              "</option>"
            );
          }),
      ) +
      '<optgroup label="Other"><option value="custom">A model folder of my own …</option></optgroup>',
  };
}
function customRow() {
  return (
    '<div class="chips" style="margin-top:6px"><input id="f-mpath" type="text" data-path="dir" value="' +
    esc(launchForm.mpath || "") +
    '" placeholder="/path/to/model (a Hugging Face folder with config.json)" style="flex:1;min-width:320px">' +
    (launchForm.kind === "eval" ? '<button type="button" class="btn small" id="f-maddgo">Add</button>' : "") +
    "</div>"
  );
}
function modelPicker(k, cat) {
  var mo, h;
  if (k === "eval") {
    mo = pickOptions(k, cat, launchForm.evalSel);
    launchForm.evalSel = launchForm.evalSel.filter(function (id) {
      return id.indexOf("m:") === 0 || mo.ok[id];
    });
    h =
      '<div class="chips">' +
      launchForm.evalSel
        .map(function (id) {
          return chip(pickName(id) + (launchForm.evalSel.length > 1 ? " ×" : ""), true, 'data-run="' + esc(id) + '"');
        })
        .join("") +
      "</div>" +
      '<select id="f-runadd" class="runsel" style="margin-top:6px" aria-label="Add a model to compare"><option value="">Add a model to compare …</option>' +
      mo.html +
      "</select>" +
      (launchForm.addCustom ? customRow() : "") +
      '<div class="sub" style="margin-top:8px">' +
      (launchForm.evalSel.length > 1
        ? launchForm.evalSel.length +
          " models chosen: one benchmark job each, side by side under Compare models when they finish."
        : "Add more models to compare them: each gets its own job.") +
      "</div>";
    var one = launchForm.evalSel[0] || "";
    if (one && one.indexOf("m:") < 0) launchForm.run = one;
    return {
      html: h + '<input type="hidden" id="f-run" value="' + esc(launchForm.run) + '">',
      base: launchForm.evalSel.length === 1 && one.indexOf("m:") === 0,
    };
  }
  mo = pickOptions(k, cat, []);
  var pick = launchForm.pick;
  if (!pick || (pick !== "custom" && pick.indexOf("m:") < 0 && !mo.ok[pick]))
    pick = launchForm.pick = launchForm.run && mo.ok[launchForm.run] ? launchForm.run : "";
  if (pick && pick !== "custom" && pick.indexOf("m:") < 0) launchForm.run = pick;
  var custom =
    pick === "custom" ||
    (pick.indexOf("m:") === 0 &&
      !cat.some(function (m) {
        return "m:" + m.path === pick;
      }));
  if (custom && pick !== "custom") {
    launchForm.mpath = pick.slice(2);
  }
  h =
    '<select id="f-pick" class="runsel" aria-label="Model">' +
    (pick ? "" : '<option value="" selected disabled>Choose a model …</option>') +
    mo.html.replace(
      'value="' + esc(custom ? "custom" : pick) + '"',
      'value="' + esc(custom ? "custom" : pick) + '" selected',
    ) +
    "</select>" +
    (custom ? customRow() : "") +
    '<div class="sub">A run you trained serves with its adapter; a base model or your own folder is used as it is.</div>';
  var more = (launchForm.serveMore = (launchForm.serveMore || []).filter(function (id) {
    return id !== pick && (id.indexOf("m:") === 0 || mo.ok[id]);
  }));
  h +=
    '<div class="chips" style="margin-top:8px">' +
    more
      .map(function (id) {
        return chip(pickName(id) + " ×", true, 'data-smore="' + esc(id) + '"');
      })
      .join("") +
    "</div>" +
    '<select id="f-smoreadd" class="runsel" style="margin-top:6px" aria-label="Add a model to compare"><option value="">Add a model to compare …</option>' +
    mo.html.replace(/<optgroup label="Other">.*?<\/optgroup>/, "") +
    "</select>";
  return {
    html: h + '<input type="hidden" id="f-run" value="' + esc(launchForm.run) + '">',
    base: custom || pick.indexOf("m:") === 0,
  };
}
function startedSay() {
  return launchForm.shareOn
    ? ". People with an API key can use it when the model is loaded."
    : ". When the model is loaded, choose Open chat on the Inference page.";
}
function serverCount() {
  return launchForm.kind === "serve" && launchForm.shareOn && launchForm.sv
    ? Math.min(8, Math.max(1, parseInt(launchForm.sv.servers, 10) || 1))
    : 1;
}
/* Who can use the model: only its owner, or people with an API key, who ask for it by a name */
function shareRow(o, sv) {
  if (!o.vllm) launchForm.shareOn = false;
  var on = !!launchForm.shareOn;
  return (
    '<div class="srow svwho"><label class="lbl">How will you use it?</label><div class="chips">' +
    chip("Chat on this dashboard", !on, 'data-who="me"') +
    chip(
      "Share with API keys",
      on,
      'data-who="key"' + (o.vllm ? "" : ' disabled title="Needs vLLM, which is not installed here"'),
    ) +
    "</div>" +
    '<div class="sub">Chat on this dashboard: only you use it, in the chat on this page. Share with API keys: people and programs such as VS Code use it through the gateway, and it has no chat here. This cannot be changed once the model is running.</div>' +
    (on
      ? '<div class="svname"><label for="f-share">Share as</label><input id="f-share" class="svin" type="text" maxlength="64" value="' +
        esc(sv.share || "") +
        '" placeholder="for example helpdesk" spellcheck="false" autocomplete="off"><label for="f-servers">Servers</label><input id="f-servers" class="svin" type="number" min="1" max="8" step="1" value="' +
        esc(sv.servers || "1") +
        '"></div><div class="sub keep">People use this name as the model. ' +
        (serverCount() > 1
          ? serverCount() + " jobs start, each on its own nodes, and the gateway shares the requests among them."
          : "For more requests, add servers: each is a job on its own nodes under the same name.") +
        " Then start the gateway and create a key on API access.</div>"
      : "") +
    "</div>" +
    toggleRow(
      "f-srestart",
      sv.restart,
      "Restart automatically",
      "If the server crashes or its node fails, it starts again, at most twice after a crash. Not after you stop it or its time is up.",
    )
  );
}
/* GPUs on each node and how one copy of the model uses them. Copies = GPUs / GPUs per copy; the job always reserves whole nodes. */
function gpuPlan(o, sv) {
  var eng = sv.engine || "ray",
    most = Math.max(1, parseInt(o.gpus_per_node, 10) || 8),
    nodes = Math.max(1, parseInt(sv.nodes, 10) || 1);
  var spread = nodes > 1 && eng === "vllm" && sv.spread === "copies" /* vLLM copies on every node, one address */,
    split = eng === "transformers" || (nodes > 1 && eng === "vllm" && !spread),
    def = eng === "transformers" ? 1 : most; /* Ray Serve and vLLM: a copy on every GPU of the node */
  var g = Math.min(most, parseInt(sv.gpus, 10) || Math.max(def, parseInt(sv.tp, 10) || 1)),
    per = split ? g : parseInt(sv.tp, 10) || 1;
  if (g % per) per = 1;
  return {
    eng: eng,
    most: most,
    nodes: nodes,
    split: split,
    def: def,
    g: g,
    per: per,
    copies: split ? 1 : (g / per) * (eng === "ray" || spread ? nodes : 1),
  };
}
function gpuSay(p) {
  var n = p.split ? p.g * p.nodes : p.per,
    on = n === 1 ? "1 GPU" : n + " GPUs",
    idle = p.most - p.g;
  return (
    (p.copies > 1
      ? p.copies + " copies of the model, " + on + " each: answers more people at the same time."
      : n > 1
        ? "One copy of the model, split over " + on + ": for a model too large for one."
        : "One copy of the model on 1 GPU.") +
    (idle
      ? " The job reserves the whole node, so " + idle + (idle === 1 ? " GPU stays" : " GPUs stay") + " unused."
      : "")
  );
}
function serveGpuRow(o, sv) {
  if (sv.engine === "auto")
    return '<div class="srow"><label class="lbl">GPUs</label><div class="sub">Auto chooses them from the model, the context length and the number of users.</div></div>';
  var p = gpuPlan(o, sv),
    i,
    a = [],
    b = [];
  for (i = 1; i <= p.most; i++)
    a.push(
      '<option value="' +
        i +
        '"' +
        (i === p.g ? " selected" : "") +
        ">" +
        i +
        (p.most > 1 && i === p.most ? " (all)" : "") +
        "</option>",
    );
  for (i = 1; i <= p.g; i++)
    if (p.g % i === 0) b.push('<option value="' + i + '"' + (i === p.per ? " selected" : "") + ">" + i + "</option>");
  return (
    '<div class="srow"><label class="lbl" for="f-gpus">GPUs per node</label><div class="svgpu"><select id="f-gpus" class="svin">' +
    a.join("") +
    "</select>" +
    (p.split || p.g === 1
      ? ""
      : '<label for="f-tp">GPUs per copy</label><select id="f-tp" class="svin">' + b.join("") + "</select>") +
    "</div>" +
    '<div class="sub">More copies answer more people at the same time. More GPUs per copy fit a larger model.</div><div class="sub keep" id="sv-gpus">' +
    gpuSay(p) +
    "</div></div>"
  );
}
/* ---- the setup a model needs: worked out on the server from the model's size (serve_pick.advise), filled in once per model ---- */
function adviceAsk() {
  var p = launchForm.pick || "",
    m = p === "custom" ? launchForm.mpath || "" : p.indexOf("m:") === 0 ? p.slice(2) : "";
  if (!p || (p === "custom" && m.charAt(0) !== "/")) return null;
  var f = { kind: "tool", tool: "recommend", serve: true, share: !!launchForm.shareOn },
    ctx = (launchForm.sv || {}).ctx;
  if (m) f.model = m;
  else f.run = p;
  if (ctx) f.context_len = ctx;
  if (launchForm.gpu) f.gpu = launchForm.gpu;
  return f;
}
function loadAdvice() {
  var f = adviceAsk(),
    key = f ? JSON.stringify(f) : "",
    a = launchForm.advice;
  if (!f) {
    launchForm.advice = null;
    return;
  }
  if (a && a.key === key) return;
  var who = f.model || f.run;
  if (!a || a.who !== who) launchForm.svOwn = false; /* another model: its own suggestion may be filled in */
  a = launchForm.advice = { key: key, who: who, busy: true };
  postLaunch(f)
    .then(function (x) {
      if (launchForm.advice !== a) return;
      a.busy = false;
      a.data = x.j && x.j.ok ? x.j.data : null;
      drawAdvice(a);
    })
    .catch(function () {
      if (launchForm.advice === a) {
        a.busy = false;
        drawAdvice(a);
      }
    });
}
function drawAdvice(a) {
  /* it arrives while the form is in use: keep what is typed and where the cursor is */
  if (launchForm.kind !== "serve" || !$("#startbox").open) return;
  var at = document.activeElement,
    id = at && at.id,
    pos = null;
  try {
    pos = at.selectionStart;
  } catch (e) {}
  [].forEach.call(document.querySelectorAll("#startfields .svin"), svRead);
  if (a.data && !launchForm.svOwn) useAdvice(a.data.use || { engine: "ray", nodes: 1, gpus: 1 });
  renderStart();
  var back = id && $("#startfields #" + id);
  if (back) {
    back.focus();
    try {
      if (pos != null) back.setSelectionRange(pos, pos);
    } catch (e) {}
  }
}
function useAdvice(u) {
  var sv = launchForm.sv;
  sv.engine = u.engine === "ray" ? "" : u.engine;
  sv.nodes = String(u.nodes);
  sv.gpus = "";
  sv.tp = u.nodes > 1 || u.gpus < 2 ? "" : String(u.gpus);
  sv.four = !!u.four_bit;
  sv.fp8 = !!u.fp8;
}
function adviceSay(u, g) {
  return (
    ENGINES[u.engine] +
    (u.four_bit ? " in 4-bit" : "") +
    " on " +
    u.nodes +
    (u.nodes === 1 ? " node" : " nodes") +
    (u.nodes > 1
      ? ", " + u.nodes * u.gpus + " GPUs in all"
      : u.gpus > 1
        ? ", " + u.gpus + " GPUs for each copy"
        : g > 1
          ? ", 1 GPU for each copy"
          : "")
  );
}
/* What is wrong with the choices in the form, for this model: a sentence, or "" */
function adviceWrong(d, sv) {
  var eng = launchForm.shareOn ? "vllm" : sv.engine || "ray",
    n = Math.max(1, parseInt(sv.nodes, 10) || 1),
    p = gpuPlan(launchForm.opts || {}, sv),
    need;
  if (eng === "auto") return d.use ? "" : "Nothing installed here can run it.";
  if (eng === "vllm") {
    if (!d.vllm) return d.vllm_problem.charAt(0).toUpperCase() + d.vllm_problem.slice(1) + ".";
    if (sv.four) return "";
    need = sv.fp8 && d.vllm_fp8 ? d.vllm_fp8 : d.vllm;
    return n * p.per < need.nodes * need.gpus
      ? "The choices below are too small: vLLM needs " +
          need.nodes +
          (need.nodes === 1 ? " node" : " nodes") +
          " with " +
          need.gpus +
          (need.gpus === 1 ? " GPU" : " GPUs") +
          (need.nodes > 1 ? " each" : " for each copy") +
          "."
      : "";
  }
  if (d.ray_problem) return d.ray_problem.charAt(0).toUpperCase() + d.ray_problem.slice(1) + ": choose vLLM.";
  need = sv.four ? d.ray_4bit || (d.ray && { nodes: 1, gpus: d.ray.gpus }) : d.ray;
  if (!need) return "The choices below do not fit: " + ENGINES[eng] + " keeps a whole copy of the model on one node.";
  return p.per < need.gpus ? "The choices below are too small: each copy needs " + need.gpus + " GPUs." : "";
}
/* a sentence when vLLM with 8-bit weights needs fewer GPUs than the suggestion */
function fp8Say(u, d) {
  var f = d.vllm_fp8,
    v = d.vllm;
  if (!f || !v || f.nodes * f.gpus >= v.nodes * v.gpus) return "";
  return (
    " With vLLM and 8-bit weights it needs " +
    (f.nodes > 1 ? f.nodes + " nodes of " + f.gpus + " GPUs" : f.gpus === 1 ? "1 GPU" : f.gpus + " GPUs") +
    " instead of " +
    v.nodes * v.gpus +
    "."
  );
}
function adviceRow(o, sv) {
  var a = launchForm.advice;
  if (!a) return "";
  if (a.busy)
    return '<div class="srow"><label class="lbl">Suggested setup</label><div class="sub keep">Working out what this model needs …</div></div>';
  var d = a.data,
    h;
  if (!d) return "";
  var u = d.use,
    size = "The model takes about " + d.weights_gb + " GB; one node holds " + d.node_gb + " GB.",
    wrong = adviceWrong(d, sv);
  if (!u)
    h =
      '<div class="sub keep" style="color:var(--warn)"><b>This model cannot be ' +
      (launchForm.shareOn ? "shared" : "run") +
      " here.</b> " +
      (d.ray_problem ? esc(d.ray_problem.charAt(0).toUpperCase() + d.ray_problem.slice(1)) + ". " : esc(size)) +
      (d.vllm_problem
        ? " To " +
          (d.ray || d.ray_4bit ? "share it" : "split it over nodes") +
          " it needs vLLM, and " +
          esc(d.vllm_problem) +
          "."
        : "") +
      "</div>";
  else {
    var eng = launchForm.shareOn ? "vllm" : sv.engine || "ray",
      p = gpuPlan(o, sv),
      same =
        eng === u.engine && (parseInt(sv.nodes, 10) || 1) === u.nodes && !!sv.four === !!u.four_bit && p.per === u.gpus;
    h =
      '<div class="advl"><span><b>' +
      esc(adviceSay(u, d.gpus_per_node)) +
      "</b></span>" +
      (same
        ? '<span class="muted">Filled in below</span>'
        : '<button type="button" class="btn small" id="f-advuse">Use it</button>') +
      '</div><div class="sub keep">' +
      esc(size) +
      (u.engine === "vllm" && u.nodes > 1 && d.ray_4bit && !launchForm.shareOn
        ? " In 4-bit it fits on one node, with slightly lower accuracy."
        : "") +
      fp8Say(u, d) +
      "</div>" +
      (wrong && !same ? '<div class="sub keep" id="f-advbad" style="color:var(--warn)">' + esc(wrong) + "</div>" : "");
  }
  return (
    '<div class="srow svadv"><label class="lbl">Suggested setup' +
    ti(
      "Worked out from the size of the model and the memory of the GPUs here. It is an estimate: a long context or many people at once need more.",
    ) +
    "</label>" +
    h +
    (d.own_code && !sv.trust
      ? '<div class="sub keep">This model runs its own Python code. If you trust it, tick Trust remote code under Advanced settings.</div>'
      : "") +
    "</div>"
  );
}
function serveRows(o, ckpt) {
  var sv = (launchForm.sv = launchForm.sv || {
    engine: "",
    nodes: "1",
    gpus: "",
    tp: "",
    dtype: "bfloat16",
    ctx: "",
    cap: "",
    users: "",
    trust: false,
    four: false,
  });
  if (launchForm.shareOn) sv.engine = "vllm"; /* API keys: vLLM only */
  var eng = sv.engine,
    ray = eng === "" || eng === "ray",
    big = eng === "vllm",
    auto = eng === "auto";
  function row(id, label, input, sub) {
    return (
      '<div class="srow"><label class="lbl" for="' +
      id +
      '">' +
      label +
      "</label>" +
      input +
      '<div class="sub">' +
      sub +
      "</div></div>"
    );
  }
  function numIn(id, v, ph, min, max) {
    return (
      '<input id="' +
      id +
      '" class="svin" type="number" min="' +
      min +
      '" max="' +
      max +
      '" step="1" value="' +
      esc(v) +
      '" placeholder="' +
      ph +
      '" style="width:160px">'
    );
  }
  function opt(v, t, dis) {
    return (
      '<option value="' + v + '"' + (eng === v ? " selected" : "") + (dis ? " disabled" : "") + ">" + t + "</option>"
    );
  }
  return (
    (ckpt ? checkpointRow() : "") +
    shareRow(o, sv) +
    row(
      "f-engine",
      "Inference engine",
      '<select id="f-engine" class="svin">' +
        (launchForm.shareOn
          ? opt("vllm", "vLLM")
          : opt("", "Ray Serve") +
            opt("vllm", "vLLM" + (o.vllm ? "" : " (not installed)"), !o.vllm) +
            opt("transformers", "Transformers") +
            opt("auto", "Auto")) +
        "</select>",
      ray
        ? "One copy of the model per GPU. Supports images, video and audio."
        : launchForm.shareOn
          ? "Models shared with API keys run on vLLM. It answers many people at once and supports tool calls and token counts."
          : eng === "vllm"
            ? "High throughput for text. Splits a large model over GPUs and nodes."
            : eng === "transformers"
              ? "One copy, one request at a time. Use it to check a model loads."
              : "Chooses the engine from the model, max context length and concurrent users.",
    ) +
    row(
      "f-snodes",
      "Nodes",
      numIn("f-snodes", sv.nodes, "1", 1, 64),
      big
        ? "Number of nodes. More than one splits the model over them, or puts a copy on each."
        : "Number of nodes. More than one spreads the copies over them.",
    ) +
    spreadRow(sv, row) +
    serveGpuRow(o, sv) +
    vllmRows(sv) +
    placementRows(o) +
    '<div class="srow"><details id="sv-adv"' +
    (launchForm.svOpen ? " open" : "") +
    "><summary>Advanced settings</summary>" +
    row(
      "f-dtype",
      "Precision",
      '<select id="f-dtype" class="svin">' +
        ["bfloat16", "float16", "float32"]
          .map(function (d) {
            return "<option" + (sv.dtype === d ? " selected" : "") + ">" + d + "</option>";
          })
          .join("") +
        "</select>",
      "Weight data type. bfloat16 is the default.",
    ) +
    row(
      "f-quant",
      "Quantization",
      '<select id="f-quant" class="svin">' +
        [
          ["", "None"],
          ["fp8", "8-bit (vLLM)"],
          ["4bit", "4-bit"],
        ]
          .filter(function (x) {
            return x[0] !== "fp8" || big;
          })
          .map(function (x) {
            var on = x[0] === "4bit" ? sv.four : x[0] === "fp8" ? sv.fp8 && !sv.four : !sv.four && !sv.fp8;
            return '<option value="' + x[0] + '"' + (on ? " selected" : "") + ">" + x[1] + "</option>";
          })
          .join("") +
        "</select>",
      "Less GPU memory. 8-bit halves it with almost no change in answers (vLLM only); 4-bit uses a quarter, with slightly lower accuracy.",
    ) +
    row(
      "f-sctx",
      "Max context length",
      numIn("f-sctx", sv.ctx, auto ? "4096" : "model default", 128, 4000000),
      "Longest prompt plus answer, in tokens. Older turns are left out to fit.",
    ) +
    row(
      "f-cap",
      "Max output tokens",
      numIn("f-cap", sv.cap, launchForm.shareOn ? "16384" : "1024", 16, 32768),
      "Longest answer the server returns, in tokens.",
    ) +
    (auto
      ? row(
          "f-users",
          "Concurrent users",
          numIn("f-users", sv.users, "1", 1, 100000),
          "Requests expected at the same time.",
        )
      : "") +
    row(
      "f-trust",
      "Trust remote code",
      '<label><input id="f-trust" class="svin" type="checkbox"' +
        (sv.trust ? " checked" : "") +
        "> Allow the model's own Python code</label>",
      "Needed only for models that ship custom code.",
    ) +
    (big
      ? toggleRow(
          "f-apart",
          sv.apart !== false,
          "Keep thinking apart",
          "Shows what the model thinks before it answers in its own part. Turn it off if answers come back empty.",
        )
      : "") +
    "</details></div>"
  );
}
/* the switches only vLLM has; a model split over several nodes cannot use them */
/* vLLM on several nodes: one copy split over them, or copies on every node behind one address */
function spreadRow(sv, row) {
  if (sv.engine !== "vllm" || !(parseInt(sv.nodes, 10) > 1)) return "";
  var copies = sv.spread === "copies";
  return row(
    "f-spread",
    "Use of the nodes",
    '<select id="f-spread" class="svin">' +
      '<option value="split"' +
      (copies ? "" : " selected") +
      ">One copy split over the nodes</option>" +
      '<option value="copies"' +
      (copies ? " selected" : "") +
      ">A copy on every node, one address</option></select>",
    "Split one copy for a model too large for one node. Copies on every node answer more people at the same time; " +
      "each copy must fit on one node.",
  );
}
function vllmRows(sv) {
  if (sv.engine !== "vllm" || parseInt(sv.nodes, 10) > 1) return "";
  return (
    specRow(sv) +
    toggleRow(
      "f-cpucache",
      sv.cpu,
      "Cache in CPU memory",
      "Keeps earlier conversations in a quarter of the node's memory, so long ones continue faster.",
    )
  );
}
/* speculative decoding: off, n-gram (guesses from the prompt) or MTP (the model's own draft layer, when it has one) */
function specRow(sv) {
  var a = launchForm.advice,
    mtp = !!(a && a.data && a.data.mtp),
    cur = sv.spec === true ? "ngram" : sv.spec || "";
  if (cur === "mtp" && !mtp) cur = sv.spec = "";
  var opts = [
    ["", "Off"],
    ["ngram", "From the prompt (n-gram)"],
  ];
  if (mtp) opts.push(["mtp", "The model's own draft layer (MTP)"]);
  return (
    '<div class="srow"><label class="lbl" for="f-spec">Speculative decoding</label><select id="f-spec" class="svin">' +
    opts
      .map(function (x) {
        return '<option value="' + x[0] + '"' + (cur === x[0] ? " selected" : "") + ">" + x[1] + "</option>";
      })
      .join("") +
    '</select><div class="sub">' +
    SPEC_SAY +
    (mtp ? " " + SPEC_MTP : "") +
    "</div></div>"
  );
}
var SPEC_SAY =
  "N-gram guesses the next words from the prompt. It is faster when answers repeat the prompt, as in editing code or summarising, and slower for free writing with many people at once.";
var SPEC_MTP = "MTP uses a small extra layer the model was trained with, and helps free writing too.";
function toggleRow(id, on, label, sub) {
  return (
    '<div class="srow"><label class="tgl"><input id="' +
    id +
    '" class="svin" type="checkbox" role="switch"' +
    (on ? " checked" : "") +
    '><span class="tgl-t" aria-hidden="true"></span><span>' +
    label +
    '</span></label><div class="sub">' +
    sub +
    "</div></div>"
  );
}
function svRead(el) {
  var sv = launchForm.sv;
  if (!sv) return;
  var k = {
    "f-engine": "engine",
    "f-snodes": "nodes",
    "f-spread": "spread",
    "f-gpus": "gpus",
    "f-tp": "tp",
    "f-dtype": "dtype",
    "f-sctx": "ctx",
    "f-cap": "cap",
    "f-users": "users",
    "f-trust": "trust",
    "f-share": "share",
    "f-servers": "servers",
    "f-srestart": "restart",
    "f-spec": "spec",
    "f-cpucache": "cpu",
    "f-apart": "apart",
  }[el.id];
  if (el.id === "f-quant") {
    sv.four = el.value === "4bit";
    sv.fp8 = el.value === "fp8";
  } else if (k) sv[k] = el.type === "checkbox" ? el.checked : el.value.trim();
}
function hoursRow(opts, def) {
  var cur = launchForm.hours === "" ? def : launchForm.hours;
  var inChips = opts.some(function (h) {
    return String(h) === String(cur);
  });
  return (
    '<div class="chips">' +
    opts
      .map(function (h) {
        return chip(h === "" ? "Longest allowed" : h + " h", String(cur) === String(h), 'data-h="' + h + '"');
      })
      .join("") +
    '<span class="muted" style="margin:0 4px 0 8px">or</span><input id="f-hours" type="number" min="1" max="' +
    launchForm.opts.max_hours +
    '" value="' +
    (inChips || cur === "" ? "" : cur) +
    '" placeholder="hours"></div>'
  );
}
