/* the details panel */
function jtabs(r) {
  var t = ["Summary"];
  if (r.st === "running" && (r.j.nodes || []).length) t.push("Nodes");
  if (r.st === "running" && r.j.linked && (r.j.kind || "train") === "train") t.push("Metrics");
  t.push("Timeline");
  t.push("Logs");
  return t;
}
function kvList(rows) {
  return (
    "<dl>" +
    rows
      .filter(function (x) {
        return x[1] != null && x[1] !== "";
      })
      .map(function (x) {
        return "<dt>" + x[0] + "</dt><dd>" + x[1] + "</dd>";
      })
      .join("") +
    "</dl>"
  );
}
function mcards(list) {
  list = list.filter(function (c) {
    return c[1] != null;
  });
  if (!list.length) return "";
  return (
    '<div class="blk"><div class="mgrid three">' +
    list
      .map(function (c) {
        return '<div class="mcard"><div class="k">' + c[0] + '</div><div class="v">' + c[1] + "</div></div>";
      })
      .join("") +
    "</div></div>"
  );
}
function jlinks(r) {
  var out = {};
  var mlOk = !(PROXY && !((state || {}).portal || {}).mlflow);
  if (r.run && r.run.run_id && r.run.experiment_id && mlOk) out.mlflow = runUrl(r.run);
  else if (mlOk && r.k === "train" && r.st === "running" && (state || {}).mlflow !== false) {
    var lastRun = ((state || {}).runs || [])
      .filter(function (x) {
        return x.experiment_id;
      })
      .sort(function (a, b) {
        return (b.started || 0) - (a.started || 0);
      })[0];
    out.mlflow = lastRun
      ? MLFLOW +
        "#/experiments/" +
        lastRun.experiment_id +
        "?searchFilter=" +
        encodeURIComponent("tags.slurm_job = '" + r.id + "'")
      : MLFLOW;
    out.mlflowWait = true;
  } /* the run is created once Ray's workers are up (about 2 min): MLflow opens at once, then the link moves to the run */
  if (!PROXY && r.st === "running" && r.k === "train" && r.j.linked)
    out.ray = "http://job-" + r.id + ".localhost:" + PORT + "/";
  return out;
}
function jsummary(r) {
  var j = r.j,
    t = j.train || {},
    h = "",
    p = jprog(r),
    L = jlinks(r),
    g = jstage(r);
  if (g && g.i < 4) h += '<div class="blk">' + jstepsBig(g) + "</div>";
  if (p && r.k === "train") {
    var right =
      r.st === "running"
        ? t.eta_s != null
          ? "Finishes about " + when(Date.now() + t.eta_s * 1000)
          : "Finish time after a few steps"
        : r.st === "queued"
          ? "Not started"
          : JSTATE[r.st].t;
    h +=
      '<div class="blk"><div class="big"><b>' +
      Math.round(p.p * 100) +
      "%</b><span>" +
      esc(p.t) +
      '</span></div><div class="pbar' +
      (r.st === "failed" ? " bad" : /completed|cancelled/.test(r.st) ? " done" : "") +
      '"><i style="width:' +
      (p.p * 100).toFixed(1) +
      '%"></i></div><div class="pmeta"><span>Elapsed ' +
      (r.st === "running" ? liveHms(r.secs) : hms(r.secs)) +
      "</span><span>" +
      esc(right) +
      "</span></div></div>";
  } else if ((r.st === "running" || r.st === "serving") && j.limit_s) {
    var used = Math.min(1, (j.elapsed_s || 0) / j.limit_s);
    h +=
      '<div class="blk"><div class="big"><b>' +
      liveHms(j.elapsed_s, j.limit_s) +
      "</b><span>of " +
      dur(j.limit_s) +
      ' time limit</span></div><div class="pbar" data-live="1"><i style="width:' +
      (used * 100).toFixed(1) +
      '%"></i></div></div>';
  }
  if (r.k === "train" && (t.loss != null || t.tok_s != null)) {
    h +=
      '<div class="blk"><h3>Live numbers<small>from the training log</small></h3></div>' +
      mcards([
        ["Loss", t.loss != null ? formatNumber(t.loss, 3) : null],
        ["Eval loss", t.eval_loss != null ? formatNumber(t.eval_loss, 3) : null],
        ["Eval accuracy", t.eval_acc != null ? formatNumber(100 * t.eval_acc, 1) + " <small>%</small>" : null],
        ["Tokens per second", t.tok_s != null ? big(t.tok_s) : null],
        ["MFU", t.mfu != null ? formatNumber(t.mfu, 1) + " <small>%</small>" : null],
        ["Step time", t.step_s != null ? formatNumber(t.step_s, 2) + " <small>s</small>" : null],
      ]);
  }
  var sv = j.serve,
    m = sv && sv.metrics,
    sec = function (v) {
      return v == null ? null : (v < 10 ? v.toFixed(1) : Math.round(v)) + " <small>s</small>";
    };
  if (m)
    h +=
      '<div class="blk"><h3>Endpoint<small>since it started</small></h3></div>' +
      mcards([
        ["Requests", esc(m.requests)],
        ["Time to first token", sec(m.avg_first_token_s)],
        ["Average response", sec(m.avg_latency_s)],
        ["Tokens per second", m.tokens_per_s != null ? esc(m.tokens_per_s) : null],
        ["Errors", esc(m.errors)],
        [
          "Replicas",
          sv.replicas_state
            ? esc((sv.replicas_state.RUNNING || 0) + " running")
            : sv.replicas
              ? esc(sv.replicas)
              : null,
        ],
      ]);
  var hosts = (j.nodes || []).map(function (n) {
    return n.host;
  });
  h +=
    '<div class="blk"><h3>Details</h3>' +
    kvList([
      ["Job ID", '<span class="mono">' + r.id + "</span>"],
      ["Kind", esc(r.kind)],
      [
        "Slurm state",
        '<span class="mono">' +
          esc(j.state) +
          "</span>" +
          (r.ended && j.exit_code ? ' · exit code <span class="mono">' + esc(j.exit_code) + "</span>" : ""),
      ],
      ["Model", sv && sv.model ? esc(sv.model) + (sv.adapter ? " + " + esc(sv.adapter) : "") : null],
      ["Run", r.run && r.run.name ? esc(r.run.name) : null],
      [
        "Resources",
        r.nodes
          ? r.nodes +
            (r.nodes === 1 ? " node" : " nodes") +
            (GPN ? " × " + GPN + " GPUs" : "") +
            (r.part ? ", " + esc(r.part) : "")
          : r.part
            ? esc(r.part)
            : null,
      ],
      ["Nodes", hosts.length ? '<span class="mono">' + esc(hosts.join(", ")) + "</span>" : null],
      ["Time limit", j.limit_s ? dur(j.limit_s) : null],
      [
        "Estimated start",
        r.st === "queued" && j.start_est && !isNaN(Date.parse(j.start_est))
          ? when(Date.parse(j.start_est)) + " (Slurm's estimate)"
          : null,
      ],
      ["Ended", r.end ? when(r.end) : null],
      [
        "MLflow run",
        L.mlflow
          ? '<a href="' +
            esc(L.mlflow) +
            '" target="_blank" rel="noopener">' +
            esc(L.mlflowWait ? "Open MLflow" : (r.run && r.run.name) || "Open") +
            "</a>" +
            (L.mlflowWait ? ' <span class="muted">(the run appears when training starts)</span>' : "")
          : null,
      ],
      ["Ray Dashboard", L.ray ? '<a href="' + esc(L.ray) + '" target="_blank" rel="noopener">Open</a>' : null],
      ["Log", j.log ? '<span class="mono">' + esc(j.log) + "</span>" : null],
      ["Command", jdiag(r).command ? cmdLine(jdiag(r).command) : null],
    ]) +
    "</div>";
  return h;
}
function jnodes(r) {
  var ns = r.j.nodes || [],
    g =
      ns.reduce(function (a, n) {
        return Math.max(a, (n.gpus || []).length);
      }, 0) ||
      GPN ||
      1,
    idx = [];
  for (var i = 0; i < g; i++) idx.push(i);
  var col = function (u) {
      return "var(--h" + Math.min(7, Math.floor((u || 0) / 12.5)) + ")";
    },
    low = [];
  var body = ns
    .map(function (n, ri) {
      var us = (n.gpus || []).map(function (x) {
          return x.util;
        }),
        have = us.filter(function (u) {
          return u != null;
        }),
        avg = have.length
          ? Math.round(
              have.reduce(function (a, b) {
                return a + b;
              }, 0) / have.length,
            )
          : null;
      us.forEach(function (u, gi) {
        if (u != null && avg != null && avg > 40 && u < avg - 40) low.push(n.host + " GPU " + gi);
      });
      return (
        '<span class="n" title="' +
        esc(n.host) +
        (n.alive ? "" : " (not answering)") +
        '">' +
        esc(n.host) +
        "</span>" +
        idx
          .map(function (gi) {
            var u = us[gi];
            return (
              '<span class="c" style="background:' +
              (u == null ? "var(--l3)" : col(u)) +
              ";animation-delay:" +
              (ri * 40 + gi * 15) +
              'ms" title="' +
              esc(n.host) +
              " GPU " +
              gi +
              ": " +
              (u == null ? "no reading" : u + "%") +
              '"></span>'
            );
          })
          .join("") +
        '<span class="a">' +
        (avg == null ? "–" : avg + "%") +
        "</span>"
      );
    })
    .join("");
  return (
    '<div class="blk"><h3>GPU load<small>refreshed every few seconds</small></h3><div class="heat" style="--g:' +
    g +
    '"><span></span>' +
    idx
      .map(function (gi) {
        return '<span class="n" style="text-align:center">' + gi + "</span>";
      })
      .join("") +
    '<span class="n" style="text-align:right">avg</span>' +
    body +
    '</div><div class="ramp"><span>0%</span><span class="r">' +
    [0, 1, 2, 3, 4, 5, 6, 7]
      .map(function (i) {
        return '<i style="background:var(--h' + i + ')"></i>';
      })
      .join("") +
    "</span><span>100%</span></div>" +
    (low.length
      ? '<p class="xhint">' +
        esc(low.slice(0, 3).join(", ")) +
        (low.length > 1 ? " are" : " is") +
        " well below the others. If it stays low, check that node.</p>"
      : "") +
    "</div>"
  );
}
function jlogs(r) {
  return (
    '<div class="logbar"><select id="loglevel" aria-label="Which lines"><option value="">All lines</option><option value="W">Warnings and errors</option><option value="E">Errors only</option></select><span class="grow"></span>' +
    '<label><input type="checkbox" id="logfollow"' +
    (JS.logFollow === false ? "" : " checked") +
    '> Follow</label><button class="xbtn ghost sm" id="logcopy" type="button">' +
    ic("copy") +
    "Copy</button></div>" +
    '<div class="logfull"><span class="muted" id="logcount">The last 400 lines</span><span class="grow"></span><a href="api/log?job=' +
    encodeURIComponent(r.id) +
    '&full=1" target="_blank" rel="noopener">View full log' +
    ic("ext") +
    '</a><a href="api/log?job=' +
    encodeURIComponent(r.id) +
    '&full=1&download=1" download>' +
    ic("down") +
    'Download</a></div><div class="plog" id="plog" role="log"><div>Loading the log…</div></div>'
  );
}
function paintLog() {
  var box = $("#plog");
  if (!box) return;
  if (!JS.logLines) {
    return;
  }
  var lvl = ($("#loglevel") || {}).value || "",
    cls = function (l) {
      return /\b(error|traceback|exception|fatal|killed)\b/i.test(l) ? "E" : /\bwarn(ing)?\b/i.test(l) ? "W" : "";
    };
  var rows = JS.logLines
    .map(function (l) {
      return [cls(l), l];
    })
    .filter(function (x) {
      return !lvl || (lvl === "E" ? x[0] === "E" : x[0]);
    });
  box.innerHTML = rows.length
    ? rows
        .map(function (x) {
          return '<div class="' + x[0] + '">' + esc(x[1]) + "</div>";
        })
        .join("")
    : "<div>No lines to show.</div>";
  if (!$("#logfollow") || $("#logfollow").checked) box.scrollTop = box.scrollHeight;
}
function loadPanelLog() {
  var id = JS.logFor;
  if (id == null) return;
  fetch("api/log?job=" + encodeURIComponent(id) + "&lines=400", { cache: "no-store" })
    .then(function (r) {
      return r.json();
    })
    .then(function (d) {
      if (JS.logFor !== id) return;
      JS.logLines = d.error ? [d.error] : d.lines || [];
      paintLog();
      var lc = $("#logcount");
      if (lc)
        lc.textContent = d.error
          ? ""
          : (d.lines || []).length >= 400
            ? "The last 400 lines"
            : (d.lines || []).length + " lines";
    })
    .catch(function () {
      JS.logLines = ["The log could not be loaded."];
      paintLog();
    });
}
function stopPanelLog() {
  clearInterval(JS.logTimer);
  JS.logTimer = null;
  JS.logFor = null;
  JS.logLines = null;
}
/* Restart: the same training job again from the start, confirmed and sent from the job panel itself */
function inStopped(id) {
  return !!(
    pathOpts &&
    (pathOpts.stopped || []).some(function (x) {
      return x.run_id === id;
    })
  );
}
function canResume(r) {
  return !!(r.run && r.run.run_id && inStopped(r.run.run_id));
}
var rearm = { id: null, until: 0 };
function restartXbtn(r, primary) {
  var on = rearm.id === String(r.id) && Date.now() < rearm.until;
  return (
    '<button class="xbtn' +
    (primary ? "" : " x2") +
    (on ? " confirm" : "") +
    '" type="button" data-restart="' +
    r.id +
    '" title="' +
    (r.k === "train"
      ? "Send the same job again from the start: same recipe and node count. Faulty nodes are skipped. Its old checkpoints are moved to a folder next to them, not deleted."
      : r.k === "serve"
        ? "Start the same endpoint again: same model, settings, partition and time limit."
        : "Run the same benchmark again: same models, tests and settings.") +
    '">' +
    (on ? "Click again to restart" : "Restart" + ic("redo")) +
    "</button>"
  );
}
document.addEventListener("click", function (e) {
  var b = e.target.closest && e.target.closest("[data-restart]");
  if (!b || b.disabled) return;
  var id = b.getAttribute("data-restart");
  if (b.getAttribute("data-sure") !== "1" && !(rearm.id === id && Date.now() < rearm.until)) {
    rearm = { id: id, until: Date.now() + 4000 };
    b.classList.add("confirm");
    b.textContent = "Click again to restart";
    setTimeout(function () {
      if (b.isConnected && rearm.id === id) {
        rearm = { id: null, until: 0 };
        b.classList.remove("confirm");
        b.innerHTML = "Restart" + (b.classList.contains("small") ? "" : ic("redo"));
      }
    }, 4000);
    return;
  }
  rearm = { id: null, until: 0 };
  b.removeAttribute("data-sure");
  b.disabled = true;
  b.innerHTML = '<span class="bspin" aria-hidden="true"></span>Restarting…';
  postLaunch({ kind: "restart", job: id, action: "start", wait: true })
    .then(function (r) {
      var j = r.j || {};
      if (j.ok && j.job) {
        toast("Restarted as job " + j.job + ".", { check: true });
        refresh();
      } else {
        toast(j.error || j.output || "Could not restart it.");
        b.disabled = false;
        b.innerHTML = "Restart" + ic("redo");
      }
    })
    .catch(function () {
      toast("The page could not reach the hub.");
      b.disabled = false;
      b.innerHTML = "Restart" + ic("redo");
    });
});
function cancelXbtn(r, label) {
  if (jstopping(r.j || r)) return stoppingBtn("xbtn x2");
  var on = armed.id === String(r.id) && Date.now() < armed.until;
  return (
    '<button class="xbtn danger' +
    (on ? " confirm" : "") +
    '" type="button" data-cancel="' +
    r.id +
    '" data-label="' +
    esc(label) +
    '">' +
    (on ? confirmText(label) : esc(label) + ic("stop")) +
    "</button>"
  );
}
function jactions(r) {
  var L = jlinks(r),
    a = [],
    logb =
      '<button class="xbtn x2" type="button" data-log="' +
      r.id +
      '" data-name="' +
      esc(r.name) +
      '" title="Open the whole log">Full log' +
      ic("ext") +
      "</button>";
  var runAttr = r.run && r.run.run_id ? ' data-run="' + esc(r.run.run_id) + '"' : "";
  var rayb = L.ray
    ? '<a class="xbtn x2" href="' +
      esc(L.ray) +
      '" target="_blank" rel="noopener" title="Open the Ray Dashboard of this job">Ray' +
      ic("ext") +
      "</a>"
    : ""; /* the job's Ray Dashboard, while its Ray head is up */
  if (r.st === "serving") {
    if (r.j.share) a.push(shareLink("xbtn"));
    else if (r.j.serve && r.j.serve.ready)
      a.push('<a class="xbtn" href="#/inference" data-chat="' + r.id + '">Open chat' + ic("chat") + "</a>");
    else a.push(logb);
    a.push(cancelXbtn(r, "Stop endpoint"));
  } else if (r.st === "running") {
    a.push(
      L.mlflow
        ? '<a class="xbtn x2" href="' +
            esc(L.mlflow) +
            '" target="_blank" rel="noopener" title="Open this run in MLflow">MLflow' +
            ic("ext") +
            "</a>"
        : logb,
    );
    if (L.ray) a.push(rayb);
    a.push(cancelXbtn(r, "Cancel job"));
  } else if (r.st === "queued") {
    a.push(logb);
    a.push(cancelXbtn(r, "Cancel job"));
  } else if ((r.st === "failed" || r.st === "cancelled") && r.k === "train") {
    if (canResume(r))
      a.push('<button class="xbtn" type="button" data-start="resume"' + runAttr + ">Resume" + ic("redo") + "</button>");
    a.push(restartXbtn(r, !canResume(r)));
    a.push(logb);
  } else if (r.st === "completed" && r.k === "train" && r.run) {
    a.push(
      '<button class="xbtn" type="button" data-start="register"' +
        runAttr +
        ">Register model" +
        ic("arrow") +
        "</button>",
    );
    a.push(restartXbtn(r, false));
    a.push(
      L.mlflow
        ? '<a class="xbtn x2" href="' +
            esc(L.mlflow) +
            '" target="_blank" rel="noopener" title="Open this run in MLflow">MLflow' +
            ic("ext") +
            "</a>"
        : logb,
    );
  } else if (/failed|cancelled|completed/.test(r.st) && (r.k === "serve" || r.k === "eval")) {
    a.push(restartXbtn(r, true));
    a.push(logb);
  } else a.push(logb);
  return a.join("");
}
/* What bhaskera-diagnose says about a job, and the command it was started with: asked once per job when its panel opens. */
JS.diag = {};
function jdiag(r) {
  var key = r.id + ":" + r.st,
    d = JS.diag[key];
  if (d) return d;
  JS.diag[key] = d = { loading: true };
  api("api/diagnose?job=" + r.id + (r.st === "failed" ? "" : "&log=0"), { headers: { "X-Requested-With": "bhaskera" } })
    .then(function (x) {
      JS.diag[key] = x.j || {};
      if (JS.sel === r.id) drawPanel(true);
    })
    .catch(function () {
      JS.diag[key] = {};
    });
  return d;
}
function evLine(n, text) {
  return (
    '<div class="evl"><button type="button" class="linkbtn mono" data-around="' +
    n +
    '" title="Show the log around this line">log line ' +
    n +
    "</button><code>" +
    esc(text || "") +
    '</code></div><div class="evx" hidden></div>'
  );
}
function jevidence(r) {
  var d = jdiag(r);
  if (d.loading) return '<div class="muted evwait">Reading the log …</div>';
  if (d.error || !d.end) return "";
  var h = "",
    e = d.end;
  if (e.state === "cancelled" || e.state === "node-check") {
    h += "<p>" + esc(e.text) + "</p>";
    if (e.line_no) h += evLine(e.line_no, e.evidence);
    (e.problems || []).forEach(function (p) {
      h += evLine(p[0], p[1]);
    });
  }
  (d.findings || []).forEach(function (f) {
    h +=
      '<div class="evf"><b>' +
      esc(f.title.charAt(0).toUpperCase() + f.title.slice(1)) +
      (f.host ? ' on <span class="mono">' + esc(f.host) + "</span>" : "") +
      "</b><p>" +
      esc(f.hint) +
      "</p>" +
      (f.line_no ? evLine(f.line_no, f.evidence) : "") +
      "</div>";
  });
  if (d.first_error)
    h +=
      "<p>No known cause matched. The first error in the log:</p>" + evLine(d.first_error.line_no, d.first_error.text);
  return h
    ? '<div class="evid"><h4>What the log shows<span class="muted"> · the same as <code>bhaskera-diagnose</code></span></h4>' +
        h +
        "</div>"
    : "";
}
document.addEventListener("click", function (e) {
  var b = e.target.closest && e.target.closest("[data-around]");
  if (!b) return;
  var x = b.parentNode.nextElementSibling;
  if (!x) return;
  if (!x.hidden) {
    x.hidden = true;
    return;
  }
  var n = Number(b.getAttribute("data-around"));
  x.hidden = false;
  x.innerHTML = '<span class="muted">Reading …</span>';
  api("api/log?job=" + JS.sel + "&around=" + n, { headers: { "X-Requested-With": "bhaskera" } }).then(function (r) {
    var j = r.j || {};
    if (j.error) {
      x.textContent = j.error;
      return;
    }
    x.innerHTML =
      '<pre class="logx">' +
      (j.rows || [])
        .map(function (row) {
          return "<span" + (row[0] === n ? ' class="hit"' : "") + "><i>" + row[0] + "</i>" + esc(row[1]) + "</span>";
        })
        .join("") +
      "</pre>";
  });
});
function jreason(r) {
  var j = r.j;
  if (r.st === "queued")
    return (
      '<div class="reason neutral">Waiting because ' +
      esc(j.reason ? waitText(j.reason) : "no nodes are free yet") +
      "." +
      (j.start_est && !isNaN(Date.parse(j.start_est))
        ? " Slurm expects it to start about " + when(Date.parse(j.start_est)) + "."
        : "") +
      "</div>"
    );
  if (r.st === "failed") {
    var why = j.reason || [];
    return (
      (r.fixed
        ? '<div class="reason" style="border-color:var(--okc,#24a148)"><b style="font-weight:600">Resolved</b> Run again as <button type="button" class="linkbtn" data-jopen="' +
          r.fixed.id +
          '">#' +
          r.fixed.id +
          "</button>, which " +
          (r.fixed.st === "completed" ? "completed" : "is " + r.fixed.st) +
          ".</div>"
        : "") +
      '<div class="reason"><b style="font-weight:600">' +
      esc(FAIL_LABEL[j.state] || "The job stopped with an error") +
      "</b>" +
      (why.length
        ? "<ul>" +
          why
            .map(function (x) {
              var w = plainWhy(x);
              return "<li>" + esc(w.charAt(0).toUpperCase() + w.slice(1)) + "</li>";
            })
            .join("") +
          "</ul>"
        : "") +
      "</div>" +
      jevidence(r)
    );
  }
  if (r.st === "cancelled") return '<div class="reason neutral">Cancelled before it finished.</div>';
  if (r.st === "completed" && j.state === "TIMEOUT")
    return '<div class="reason neutral">The endpoint ran until its time limit, which is how endpoints end. Start it again from Serve to chat more.</div>';
  return "";
}
function jbody(r) {
  return JS.ptab === "Nodes"
    ? jnodes(r)
    : JS.ptab === "Logs"
      ? jlogs(r)
      : JS.ptab === "Metrics"
        ? jmetrics(r)
        : JS.ptab === "Timeline"
          ? jtimeline(r)
          : jsummary(r);
}
/* What happened, and when: Slurm's times (submitted, started, ended) and the stages the job and its trainer recorded. */
JS.tl = {};
function tlEvents(r) {
  var c = JS.tl[r.id],
    live = /running|queued|serving/.test(r.st);
  if (!c || (!c.loading && live && Date.now() - c.at > 20000)) {
    var keep = c && c.ev;
    JS.tl[r.id] = c = { loading: !keep, at: Date.now(), ev: keep || [] };
    api("api/timeline?job=" + r.id, { headers: { "X-Requested-With": "bhaskera" } })
      .then(function (x) {
        JS.tl[r.id] = { at: Date.now(), ev: (x.j && x.j.events) || [] };
        if (JS.sel === r.id && JS.ptab === "Timeline") drawPanel(true);
      })
      .catch(function () {
        JS.tl[r.id] = { at: Date.now(), ev: [] };
      });
  }
  return c;
}
var TL_NAME = {
  "node-check": "Node check started",
  "node-check-ok": "Node check passed",
  "node-check-failed": "Node check found a problem",
  ray: "Ray starting on the nodes",
  "first-step": "First training step done",
  eval: "Evaluation",
  checkpoint: "Checkpoint saved",
  finished: "Training finished",
  ended: "Job script finished",
  restarted: "Restarted",
};
var TL_PHASE = {
  "distributed init": "connecting the GPUs",
  build_model: "loading the model",
  wrap_model: "preparing the model for the GPUs",
  "resume checkpoint": "looking for a checkpoint to resume",
  "first batch + first step": "running the first step",
};
function tlTime(v) {
  if (!v) return null;
  var t = typeof v === "number" ? v * 1000 : Date.parse(v);
  return isNaN(t) ? null : t;
}
function jtimeline(r) {
  var j = r.j,
    c = tlEvents(r),
    now = Date.now(),
    rows = [];
  var sub = tlTime(j.submitted),
    start =
      tlTime(j.started) ||
      (r.st === "running" && r.secs != null ? now - r.secs * 1000 : r.end && r.secs ? r.end - r.secs * 1000 : null),
    end = r.end || null;
  if (sub) rows.push({ t: sub, k: "slurm", name: "Submitted", d: "waiting in the " + (r.part || "") + " queue" });
  if (start)
    rows.push({
      t: start,
      k: "slurm",
      name: "Nodes given",
      d:
        (r.nodes ? r.nodes + (r.nodes === 1 ? " node" : " nodes") : "") +
        ((j.nodes || []).length
          ? ": " +
            j.nodes
              .map(function (n) {
                return n.host || n;
              })
              .join(", ")
          : ""),
    });
  (c.ev || []).forEach(function (e) {
    if (e.event === "started") return;
    rows.push({
      t: e.t * 1000,
      k: e.event,
      name: e.event === "phase" ? "Start-up: " + (TL_PHASE[e.detail] || e.detail) : TL_NAME[e.event] || e.event,
      d: e.event === "phase" ? "" : e.detail,
    });
  });
  if (end)
    rows.push({
      t: end,
      k: "slurm",
      name: "Ended",
      d: (j.state || "") + (j.exit_code ? " · exit code " + String(j.exit_code).split(":")[0] : ""),
    });
  else if (r.st === "queued")
    rows.push({
      t: now,
      k: "now",
      name: "Now",
      d:
        "still waiting" +
        (j.start_est && tlTime(j.start_est) ? "; Slurm expects it to start at " + when(tlTime(j.start_est)) : ""),
    });
  else rows.push({ t: now, k: "now", name: "Now", d: "still running" });
  rows.sort(function (a, b) {
    return a.t - b.t;
  });
  /* where the time went: queue, setting up, training, wrap-up */
  var first = (c.ev || []).filter(function (e) {
      return e.event === "first-step";
    })[0],
    fin = (c.ev || []).filter(function (e) {
      return e.event === "finished" || e.event === "ended";
    })[0];
  var t1 = first ? first.t * 1000 : null,
    t2 = fin ? fin.t * 1000 : null,
    last = end || now,
    parts = [];
  if (sub && start) parts.push(["Queue", start - sub, "q"]);
  if (start && t1) parts.push(["Setting up", t1 - start, "s"]);
  if (t1) parts.push(["Training", (t2 || last) - t1, "t"]);
  if (t2 && end && end > t2) parts.push(["Wrap-up", end - t2, "w"]);
  if (start && !t1) parts.push([r.st === "running" ? "Running" : "Ran", last - start, "t"]);
  var total = parts.reduce(function (a, p) {
    return a + Math.max(0, p[1]);
  }, 0);
  var bar =
    total > 0
      ? '<div class="tlbar" role="img" aria-label="' +
        esc(
          parts
            .map(function (p) {
              return p[0] + " " + dur(p[1] / 1000);
            })
            .join(", "),
        ) +
        '">' +
        parts
          .map(function (p) {
            var w = (Math.max(0, p[1]) / total) * 100;
            return (
              '<i class="tl' +
              p[2] +
              '" style="width:' +
              w.toFixed(2) +
              '%" title="' +
              esc(p[0] + ": " + dur(p[1] / 1000)) +
              '"></i>'
            );
          })
          .join("") +
        '</div><div class="tllegend">' +
        parts
          .map(function (p) {
            return (
              '<span><i class="tl' +
              p[2] +
              '"></i>' +
              esc(p[0]) +
              " <b>" +
              dur(Math.max(0, p[1]) / 1000) +
              "</b></span>"
            );
          })
          .join("") +
        "</div>"
      : "";
  var gaps = rows.map(function (x, i) {
      return i < rows.length - 1 ? rows[i + 1].t - x.t : 0;
    }),
    big = gaps.indexOf(Math.max.apply(null, gaps));
  var list =
    '<ol class="tl">' +
    rows
      .map(function (x, i) {
        var g = gaps[i];
        return (
          '<li class="' +
          (x.k === "node-check-failed" ? "bad" : x.k === "now" ? "now" : "") +
          (i === big && g > 60000 && rows.length > 2 ? " long" : "") +
          '"><span class="tltime mono">' +
          esc(
            new Date(x.t).toLocaleTimeString([], {
              hour: "2-digit",
              minute: "2-digit",
              second: "2-digit",
              hour12: false,
            }),
          ) +
          "</span><div><b>" +
          esc(x.name) +
          "</b>" +
          (x.d ? '<span class="muted"> ' + esc(x.d) + "</span>" : "") +
          (i < rows.length - 1 && g >= 1000
            ? '<span class="tlg">' +
              dur(g / 1000) +
              (i === big && g > 60000 && rows.length > 2 ? " · the longest stage" : "") +
              "</span>"
            : "") +
          "</div></li>"
        );
      })
      .join("") +
    "</ol>";
  var note = c.loading
    ? '<p class="muted">Reading the timeline …</p>'
    : !(c.ev || []).length && (j.kind || r.k) === "train" && r.st !== "queued"
      ? '<p class="muted tlnote">Only Slurm\'s times are known for this job. Training jobs started from now on also record each stage inside the job: the node check, Ray, model loading, the first step, every evaluation and checkpoint.</p>'
      : "";
  return (
    '<div class="blk"><h3>Where the time went</h3>' +
    (bar || '<p class="muted">Not started yet.</p>') +
    '</div><div class="blk"><h3>What happened</h3>' +
    list +
    note +
    "</div>"
  );
}
function drawPanel(refresh) {
  var r = JS.sel != null ? jrow(JS.sel) : null;
  document.body.classList.toggle("open", !!r);
  if (!r) {
    stopPanelLog();
    return;
  }
  var tabs = jtabs(r);
  if (tabs.indexOf(JS.ptab) < 0) JS.ptab = "Summary";
  if (refresh && $("#panel .pbody") && $("#panel").getAttribute("data-for") === String(r.id)) {
    /* each part is replaced only when it changed, without its entry animation, and focus stays where it was */
    var pb = $("#panel .pbody");
    pb.classList.add("settled");
    if (JS.ptab !== "Logs" && JS.ptab !== "Metrics") {
      var body = jbody(r);
      if (pb._h !== body) {
        var top = pb.scrollTop;
        pb.innerHTML = body;
        pb._h = body;
        pb.scrollTop = top;
      }
    }
    var pf = $("#panel .pfoot"),
      acts = jactions(r);
    if (pf._h !== acts) {
      var foc = pf.contains(document.activeElement) ? document.activeElement.textContent : null;
      pf.innerHTML = acts;
      pf._h = acts;
      if (foc != null)
        [].some.call(pf.querySelectorAll("button"), function (b) {
          if (b.textContent === foc) b.focus();
          return b.textContent === foc;
        });
    }
    var tag = jTag(r),
      st = $("#panel .phd .st");
    if (st && st.outerHTML !== tag) st.outerHTML = tag;
    var rs = jreason(r),
      rb = $("#panel .prsn");
    if (rb && rb._h !== rs) {
      rb.innerHTML = rs;
      rb._h = rs;
    } /* only when it changed: an open log excerpt stays open */
    return;
  }
  $("#panel").setAttribute("data-for", r.id);
  $("#panel").innerHTML =
    '<div class="phd"><div class="w"><small>' +
    esc(r.kind) +
    " · #" +
    r.id +
    "</small><h2>" +
    esc(r.name) +
    "</h2>" +
    jTag(r) +
    (flCanDraw(r)
      ? '<button type="button" class="flbtn" data-flow="' + r.id + '">' + ic("flow") + "How it runs</button>"
      : "") +
    '</div><button class="ibtn" id="pclose" type="button" aria-label="Close details">' +
    ic("close") +
    "</button></div>" +
    '<div class="prsn">' +
    jreason(r) +
    '</div><div class="ptabs" role="tablist">' +
    tabs
      .map(function (t) {
        return (
          '<button role="tab" type="button" data-p="' +
          t +
          '" class="' +
          (t === JS.ptab ? "on" : "") +
          '" aria-selected="' +
          (t === JS.ptab) +
          '">' +
          t +
          "</button>"
        );
      })
      .join("") +
    "</div>" +
    '<div class="pbody">' +
    jbody(r) +
    '</div><div class="pfoot">' +
    jactions(r) +
    "</div>";
  cink($("#panel .ptabs"));
  panelLogTimer();
  $("#panel .prsn")._h = jreason(r);
}
