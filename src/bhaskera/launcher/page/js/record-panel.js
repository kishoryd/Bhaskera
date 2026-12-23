/* ---- right-side panel for one dataset version, trained model version or model folder ---- */
var RS = null;
function sideOpen(o) {
  RS = o;
  var keep = o.keep && $("#rpanel .pbody") ? $("#rpanel .pbody").scrollTop : 0;
  $("#rpanel").innerHTML =
    '<div class="phd"><div class="w"><small>' +
    esc(o.sub) +
    "</small><h2>" +
    esc(o.title) +
    "</h2>" +
    (o.tags || "") +
    '</div><button class="ibtn" id="rpclose" type="button" aria-label="Close details">' +
    ic("close") +
    "</button></div>" +
    (o.note ? '<div class="pnote">' + esc(o.note) + "</div>" : "") +
    '<div class="pbody" id="rpbody">' +
    o.html +
    "</div>" +
    (o.actions && o.actions.length ? '<div class="pfoot">' + o.actions.join("") + "</div>" : "");
  document.body.classList.add("ropen");
  if (keep) $("#rpanel .pbody").scrollTop = keep;
  sideMark();
}
function sideClose() {
  RS = null;
  document.body.classList.remove("ropen");
  sideMark();
}
function sideMark() {
  document.querySelectorAll("tr[data-side]").forEach(function (tr) {
    tr.classList.toggle("on", !!RS && tr.getAttribute("data-side") === RS.key);
  });
}
function sideRefresh() {
  if (!RS || !document.body.classList.contains("ropen") || RS.editing) return; /* never wipe a form being filled in */
  var k = RS.key.split("|");
  if (k[0] === "data") {
    if (findData(k[1], k[2])) analyseData(k[1], k[2], true);
    else sideClose();
  } else if (k[0] === "model") {
    var m = (regModels || []).filter(function (x) {
      return x.name === k[1];
    })[0];
    if (
      m &&
      (m.refs || []).some(function (x) {
        return String(x.version) === k[2];
      })
    )
      analyseModel(k[1], k[2], true);
    else sideClose();
  } else if (k[0] === "run") {
    if (findRun(k[1])) runDetails(k[1], true);
    else sideClose();
  } else if (k[0] === "eval") {
    if (findRun(k[1])) evDetails(k[1], true);
    else sideClose();
  } else if (k[0] === "mdir") {
    if (
      !((pathOpts && pathOpts.model_dirs) || []).some(function (x) {
        return x.path === k[1];
      })
    )
      sideClose();
  }
}
function runDetails(id, keep) {
  var r = findRun(id);
  if (!r) return;
  var facts =
    kv("Status", runBadge(r)) +
    kv("Started", r.started ? ago(r.started) : "–") +
    kv("Training time", r.duration_s != null ? dur(r.duration_s) : "–") +
    (r.job ? kv("Slurm job", '<span class="mono">#' + esc(r.job) + "</span>") : "") +
    (r.group ? kv("Group", esc(r.group)) : "") +
    kv("Run ID", '<span class="mono" style="word-break:break-all;font-size:13px">' + esc(r.run_id) + "</span>");
  var h = analysisCard("Summary", "<table>" + facts + "</table>");
  var mt =
    kv("Final training loss", formatNumber(r.loss, 3)) +
    kv("Best eval loss", formatNumber(r.eval_loss, 3)) +
    (r.eval_acc != null ? kv("Eval accuracy", formatNumber(100 * r.eval_acc, 1) + " %") : "") +
    (r.mfu != null ? kv("GPU use (MFU)", formatNumber(r.mfu, 1) + " %") : "") +
    (r.energy_kwh != null
      ? kv(
          "GPU energy",
          formatEnergy(r.energy_kwh) +
            (r.avg_kw != null ? ' <span class="muted">at ' + formatNumber(r.avg_kw, 2) + " kW on average</span>" : ""),
        )
      : "");
  h += analysisCard("Results", "<table>" + mt + "</table>");
  var sc = r.lm_scores || {},
    keys = Object.keys(sc);
  if (keys.length)
    h += analysisCard(
      "Benchmarks",
      '<table><thead><tr><th style="text-align:left">Test</th><th class="num">Base</th><th class="num">This run</th><th class="num">Change</th></tr></thead><tbody>' +
        keys
          .map(function (k) {
            var b = sc[k].base,
              t = sc[k].tuned,
              dl = b != null && t != null ? t - b : null;
            return (
              "<tr><td>" +
              esc(k.replace(/_/g, " ")) +
              '</td><td class="num">' +
              (b != null ? formatNumber(100 * b, 1) : "–") +
              '</td><td class="num">' +
              (t != null ? formatNumber(100 * t, 1) : "–") +
              '</td><td class="num">' +
              (dl != null ? (dl >= 0 ? "+" : "") + formatNumber(100 * dl, 1) : "–") +
              "</td></tr>"
            );
          })
          .join("") +
        "</tbody></table>",
    );
  h += analysisCard(
    "Trained on",
    r.dataset
      ? "<b>" +
          esc(r.dataset.name) +
          " v" +
          esc(r.dataset.version) +
          "</b>" +
          (r.dataset.status === "changed"
            ? ' <span class="muted">(the files differed from the registered version)</span>'
            : "")
      : '<span class="muted">This run did not record a registered dataset.</span>',
  );
  var saved = [];
  (regModels || []).forEach(function (m) {
    (m.refs || []).forEach(function (x) {
      if (x.run_id === r.run_id) saved.push(m.name + " v" + x.version);
    });
  });
  var full = ((pathOpts && pathOpts.model_dirs) || []).filter(function (d) {
    return d.source === "merged" && d.run === r.run_id;
  });
  h += analysisCard(
    "Saved as",
    saved.length || full.length
      ? "<table>" +
          (saved.length
            ? kv(
                "Registered",
                saved
                  .map(function (n) {
                    return '<span class="chip">' + esc(n) + "</span>";
                  })
                  .join(" "),
              )
            : "") +
          (full.length
            ? kv(
                "Full model",
                full
                  .map(function (d) {
                    return '<span class="mono" title="' + esc(d.path) + '">' + esc(d.name) + "</span>";
                  })
                  .join(", "),
              )
            : "") +
          "</table>"
      : '<span class="muted">Not registered or saved as a full model yet.</span>',
  );
  var rid = esc(r.run_id),
    acts = [],
    done = r.status !== "RUNNING";
  if (r.has_model && done)
    acts.push(
      xb("", 'data-start="serve" data-run="' + rid + '"', "Chat"),
      xb("x2", 'data-start="eval" data-run="' + rid + '"', "Benchmark"),
    );
  else if ((r.status === "FAILED" || r.status === "KILLED" || r.stale) && r.job && inStopped(r.run_id))
    acts.push(xb("", 'data-start="resume" data-run="' + rid + '"', "Resume"));
  if (r.has_model && done && !saved.length)
    acts.push(
      xb("x2", 'data-start="register" data-run="' + rid + '" title="Register this run as a model"', "Register"),
    );
  if (r.has_model && done && (r.eval_loss != null || keys.length))
    acts.push(xb("x2", 'data-start="tools" data-tool="export" data-run="' + rid + '"', "Save as full model"));
  if (!(PROXY && !(state.portal && state.portal.mlflow)))
    acts.push(
      '<a class="xbtn x2 xic" href="' +
        esc(runUrl(r)) +
        '" target="_blank" rel="noopener" title="Open this run in MLflow" aria-label="Open this run in MLflow">' +
        ic("ext") +
        "</a>",
    );
  if (!done ? r.stale : true)
    acts.push(
      xb(
        "danger xic",
        'data-rm="' + rid + '" title="Remove from the list" aria-label="Remove from the list"',
        ic("trash"),
      ),
    );
  sideOpen({
    key: "run|" + r.run_id,
    sub: "Training run" + (r.job ? " · #" + r.job : ""),
    title: r.name,
    tags: r.group ? '<span class="chip">' + esc(r.group) + "</span>" : "",
    html: h,
    actions: acts,
    keep: keep,
  });
}
function evDetails(id, keep) {
  var r = findRun(id);
  if (!r) return;
  var sc = r.lm_scores || {},
    ks = Object.keys(sc).sort(),
    st = evStats(r);
  var reg = [];
  (regModels || []).forEach(function (m) {
    (m.refs || []).forEach(function (x) {
      if (x.run_id === r.run_id) reg.push(m.name + " v" + x.version);
    });
  });
  var pct = function (v) {
    return v == null ? "–" : formatNumber(100 * v, 1);
  };
  var h = analysisCard(
    "Summary",
    "<table>" +
      kv("Tests", String(st.n)) +
      kv("Average change", evChange(st.avg) + ' <span class="muted">points vs the base model</span>') +
      (st.best ? kv("Best gain", esc(st.best.k.replace(/_/g, " ")) + " " + evChange(st.best.d)) : "") +
      (reg.length
        ? kv(
            "Registered as",
            reg
              .map(function (n) {
                return '<span class="chip">' + esc(n) + "</span>";
              })
              .join(" "),
          )
        : "") +
      kv(
        "Trained",
        (r.started ? ago(r.started) : "–") + (r.job ? ' <span class="muted">· job #' + esc(r.job) + "</span>" : ""),
      ) +
      "</table>",
  );
  h += analysisCard(
    "Scores",
    '<table><thead><tr><th style="text-align:left">Test</th><th class="num">Base</th><th class="num">This model</th><th class="num">Change</th></tr></thead><tbody>' +
      ks
        .map(function (k) {
          var x = sc[k] || {},
            dl = x.base != null && x.tuned != null ? x.tuned - x.base : null;
          return (
            "<tr><td>" +
            esc(k.replace(/_/g, " ")) +
            '</td><td class="num">' +
            pct(x.base) +
            '</td><td class="num"><b style="font-weight:500">' +
            pct(x.tuned) +
            '</b></td><td class="num">' +
            evChange(dl) +
            "</td></tr>"
          );
        })
        .join("") +
      '</tbody></table><div class="muted" style="font-size:13px;margin-top:8px">Scores are percent. Change is in points against the base model the run started from.</div>',
  );
  h += analysisCard(
    "Training",
    "<table>" +
      kv("Final training loss", formatNumber(r.loss, 3)) +
      kv("Best eval loss", formatNumber(r.eval_loss, 3)) +
      (r.dataset ? kv("Data", esc(r.dataset.name) + " v" + esc(r.dataset.version)) : "") +
      "</table>",
  );
  var rid = esc(r.run_id),
    on = !!compareSelection[r.run_id],
    acts = [];
  acts.push(
    xb(
      on ? "x2" : "",
      'data-cmp="' + rid + '" title="' + (on ? "Take it out of the comparison" : "Add it to the comparison") + '"',
      on ? "Stop comparing" : "Compare",
    ),
  );
  if (r.has_model)
    acts.push(
      xb("x2", 'data-start="eval" data-run="' + rid + '"', "Benchmark again"),
      xb("x2", 'data-start="serve" data-run="' + rid + '"', "Chat"),
    );
  if (r.has_model && !reg.length)
    acts.push(
      xb("x2", 'data-start="register" data-run="' + rid + '" title="Register this run as a model"', "Register"),
    );
  if (!(PROXY && !(state.portal && state.portal.mlflow)))
    acts.push(
      '<a class="xbtn x2 xic" href="' +
        esc(runUrl(r)) +
        '" target="_blank" rel="noopener" title="Open this run in MLflow" aria-label="Open this run in MLflow">' +
        ic("ext") +
        "</a>",
    );
  sideOpen({ key: "eval|" + r.run_id, sub: "Benchmark results", title: r.name, html: h, actions: acts, keep: keep });
}
function xb(cls, attrs, label) {
  return '<button class="xbtn' + (cls ? " " + cls : "") + '" type="button" ' + attrs + ">" + label + "</button>";
}
document.addEventListener("click", function (e) {
  var t = e.target;
  if (t.closest && t.closest("#rpclose")) {
    sideClose();
    return;
  }
  var tr = t.closest && t.closest("tr[data-side]");
  if (!tr || t.closest("button,a,input,summary,details,.runact,.noteic")) return;
  var k = tr.getAttribute("data-side");
  if (RS && RS.key === k && document.body.classList.contains("ropen")) {
    sideClose();
    return;
  }
  sideOpenKey(k);
});
function sideOpenKey(k) {
  var p = k.split("|");
  if (p[0] === "data") analyseData(p[1], p[2]);
  else if (p[0] === "model") analyseModel(p[1], p[2]);
  else if (p[0] === "run") runDetails(p[1]);
  else if (p[0] === "eval") evDetails(p[1]);
  else if (p[0] === "person") personDetails(k.slice(7));
  else modelDetails(p[1]);
}
document.addEventListener("keydown", function (e) {
  if (e.key === "Escape" && RS && !document.querySelector("dialog[open]") && !popFor) sideClose();
});
function openAna(title, html) {
  $("#anatitle").textContent = title;
  $("#anabody").innerHTML = html;
  if (!$("#anabox").open) $("#anabox").showModal();
  $("#anabody").scrollTop = 0;
}
$("#anaclose").addEventListener("click", function () {
  $("#anabox").close();
});
document.addEventListener("click", function (e) {
  var b = e.target.closest && e.target.closest("[data-ana]");
  if (!b) return;
  var n = b.getAttribute("data-n"),
    v = b.getAttribute("data-v");
  closeRowMenus();
  if (b.getAttribute("data-ana") === "model") analyseModel(n, v);
  else analyseData(n, v);
});

function renderRegSum() {
  return;
}
function renderRegSumOld(rows) {
  var ds = (pathOpts && pathOpts.datasets) || [],
    nv = 0;
  ds.forEach(function (d) {
    nv += d.versions.length;
  });
  var nm = (regModels || []).length,
    mv = 0;
  (regModels || []).forEach(function (m) {
    mv += (m.refs || []).length;
  });
  var used = 0;
  ((state && state.runs) || []).forEach(function (r) {
    if (r.dataset && r.dataset.name) used++;
  });
  $("#regsum").innerHTML =
    stat("Registered models", nm, mv + (mv === 1 ? " version" : " versions")) +
    stat("Datasets", ds.length, nv + (nv === 1 ? " version" : " versions")) +
    stat("Runs with recorded data", used, "of " + ((state && state.runs) || []).length + " runs");
}
