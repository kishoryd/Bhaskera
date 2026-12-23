/* ---- jobs ---- */
var openNodes = {};
function nodesHtml(nodes, id) {
  if (!nodes || !nodes.length) return "";
  return (
    '<details class="nodebox" data-job="' +
    esc(id) +
    '"' +
    (openNodes[id] ? " open" : "") +
    "><summary>GPU load per node (" +
    nodes.length +
    ')</summary><div class="nodes">' +
    nodes
      .map(function (n) {
        var gpus = (n.gpus || [])
          .map(function (g, i) {
            var u = g.util == null ? 0 : g.util;
            return (
              '<div class="gpu"><span>GPU ' +
              i +
              '</span><div class="bar' +
              (u >= 97 ? " hot" : "") +
              '"><i style="width:' +
              u +
              '%"></i></div><span>' +
              (g.util == null ? "–" : u + "%") +
              "</span></div>"
            );
          })
          .join("");
        return (
          '<div class="node"><div class="h"><b>' +
          esc(n.host) +
          '</b><span class="muted">' +
          (n.alive ? "up" : "down") +
          "</span></div>" +
          gpus +
          "</div>"
        );
      })
      .join("") +
    "</div></details>"
  );
}
function confirmText(label) {
  return "Confirm " + String(label).split(" ")[0].toLowerCase();
} /* "Confirm cancel", "Confirm stop": short enough for the button */
var armed = { id: null, until: 0 },
  STOPPING = {}; /* jobs asked to stop: Slurm can take a while to end them */
function jstopping(j) {
  var t = STOPPING[String(j.id)];
  return j.state === "COMPLETING" || !!(t && Date.now() - t < 15 * 60000);
}
function stoppingBtn(cls) {
  return (
    '<button class="' +
    cls +
    '" type="button" disabled title="The cluster is ending this job; it leaves this list when it has stopped">Stopping …</button>'
  );
}
function cancelBtn(j, label, cls) {
  if (jstopping(j)) return stoppingBtn("btn " + (cls || ""));
  var on = armed.id === String(j.id) && Date.now() < armed.until;
  return (
    '<button class="btn ' +
    (cls || "") +
    (on ? " confirm" : "") +
    '" data-cancel="' +
    esc(j.id) +
    '" data-label="' +
    esc(label) +
    '" title="Stops this job on the cluster">' +
    (on ? confirmText(label) : label) +
    "</button>"
  );
}
function jobLabel(j) {
  return String(j.name || "").replace(/^bhaskera-(train|serve|eval|judge|tokenize|tool)-/, "") || j.name;
} /* Slurm names are bhaskera-<task>-<name>; the card shows the task as a chip */
function serviceCard(j) {
  var running = j.state === "RUNNING" || j.state === "COMPLETING",
    s = j.serve || {},
    serve = j.kind === "serve";
  var h =
    '<article class="card job" data-job-card="' +
    esc(j.id) +
    '"><div class="job-head">' +
    badge(j.state) +
    '<span class="job-name">' +
    esc(jobLabel(j)) +
    '</span><span class="muted mono">#' +
    esc(j.id) +
    "</span>" +
    '<div class="meta"><span class="chip">' +
    (serve ? "endpoint" : "benchmark") +
    '</span><span class="chip">' +
    esc(j.partition) +
    "</span>" +
    (!running && j.reason ? '<span class="chip">' + esc(j.reason) + "</span>" : "") +
    "</div></div>";
  h += etaLine(j);
  if (!running)
    return h + '<div class="actions" style="margin-top:12px">' + cancelBtn(j, "Cancel job") + "</div></article>";
  var used = j.limit_s ? Math.min(100, Math.round((100 * j.elapsed_s) / j.limit_s)) : null;
  h +=
    '<div class="progress"><div class="row"><span>' +
    (serve
      ? s.ready
        ? "<b>Ready</b> · " + esc(s.model || "") + (s.adapter ? " + adapter " + esc(s.adapter) : "")
        : "loading the model (a few minutes)"
      : "running the benchmarks") +
    "</span><span>" +
    dur(j.elapsed_s) +
    (j.limit_s ? " of " + dur(j.limit_s) : "") +
    "</span></div>" +
    (used != null
      ? '<div class="bar thin' + (used >= 85 ? " hot" : "") + '"><i style="width:' + used + '%"></i></div>'
      : "") +
    "</div>" +
    (serve && s.ready ? serveMetrics(s) : "") +
    '<div class="actions">' +
    (serve && j.share
      ? shareLink("btn primary")
      : serve && s.ready
        ? '<a class="btn primary" href="#/inference" data-chat="' + esc(j.id) + '">' + ICON.flask + "Open the chat</a>"
        : "") +
    '<button class="btn" data-log="' +
    esc(j.id) +
    '" data-name="' +
    esc(jobLabel(j)) +
    '">' +
    ICON.log +
    "Logs</button>" +
    cancelBtn(j, serve ? "Stop endpoint" : "Cancel job") +
    "</div></article>";
  return h;
}
function serveMetrics(s) {
  /* live numbers from the server: requests, answer time, speed, model copies */
  var m = s.metrics;
  if (!m) return "";
  var sec = function (v) {
    return v == null ? "–" : (v < 10 ? v.toFixed(1) : Math.round(v)) + " s";
  };
  var tiles = [
    tile("Requests", esc(m.requests) + (m.in_flight ? " <small>· " + esc(m.in_flight) + " in progress</small>" : "")),
    tile("Time to first token", sec(m.avg_first_token_s)),
    tile("Average response time", sec(m.avg_latency_s)),
    tile("Throughput", m.tokens_per_s == null ? "–" : esc(m.tokens_per_s) + " <small>tokens/s</small>"),
    tile(
      "Errors",
      "<span" + (m.errors ? ' style="color:var(--danger,#c0392b)"' : "") + ">" + esc(m.errors) + "</span>",
    ),
  ];
  var r = s.replicas_state;
  if (r && Object.keys(r).length) {
    var tot = 0;
    Object.keys(r).forEach(function (k) {
      tot += r[k];
    });
    var bad = Object.keys(r)
      .filter(function (k) {
        return k !== "RUNNING";
      })
      .map(function (k) {
        return r[k] + " " + k.toLowerCase();
      })
      .join(", ");
    tiles.push(
      tile(
        "Replicas",
        esc((r.RUNNING || 0) + " / " + tot) + " <small>running" + (bad ? " · " + esc(bad) : "") + "</small>",
      ),
    );
  } else if (s.replicas) tiles.push(tile("Replicas", esc(s.replicas)));
  return (
    '<div class="tiles" title="Since the server started; refreshed every few seconds">' + tiles.join("") + "</div>"
  );
}
function when(ts) {
  /* clock time, with the day when it is not today */
  var d = new Date(ts),
    now = new Date(),
    t = d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  if (d.toDateString() === now.toDateString()) return t;
  var tm = new Date(now.getTime() + 86400000);
  if (d.toDateString() === tm.toDateString()) return "tomorrow " + t;
  return d.toLocaleDateString([], { day: "numeric", month: "short" }) + " " + t;
}
function etaLine(j) {
  /* one line under the job's name: when it should start or end */
  var t = j.train || {},
    now = Date.now(),
    lim = j.limit_s,
    el = j.elapsed_s || 0;
  if (j.state === "PENDING") {
    var st = j.start_est ? Date.parse(j.start_est) : NaN;
    return (
      '<div class="eta">' +
      (isNaN(st)
        ? "Start time not known yet"
        : "Estimated start <b>" +
          when(st) +
          "</b> <span title=\"Slurm's own guess; it changes as other jobs end\">(Slurm's estimate)</span>") +
      (lim ? " · then runs for up to <b>" + dur(lim) + "</b> (time limit)" : "") +
      "</div>"
    );
  }
  if (j.state !== "RUNNING") return "";
  if (t.eta_s != null) {
    var end = now + t.eta_s * 1000,
      over = lim && el + t.eta_s > lim;
    return (
      '<div class="eta">Estimated finish <b>' +
      when(end) +
      "</b> · about " +
      dur(t.eta_s) +
      " left · total about " +
      dur(el + t.eta_s) +
      (over
        ? ' · <span style="color:var(--danger,#c0392b)">longer than the time limit: resume it after it stops</span>'
        : "") +
      "</div>"
    );
  }
  if (lim)
    return (
      '<div class="eta">Ends by <b>' +
      when(now + (lim - el) * 1000) +
      "</b> at the latest (time limit)" +
      (j.kind === "train" ? "; a finish estimate appears once steps are logged" : "") +
      "</div>"
    );
  return "";
}
function num(v) {
  return v >= 10000 ? Math.round(v / 1000) + "k" : v >= 100 ? String(Math.round(v)) : String(Math.round(v * 10) / 10);
}
function creditTile(c) {
  /* the allocation as a ring: used (filled) and free, from Slurm or the site's command */
  if (!c || c.error || c.used == null) return "";
  var title =
    "Account " +
    c.account +
    (c.source === "slurm" ? " (Slurm limit; refreshed every 5 min)" : " (refreshed every 5 min)");
  if (!c.total)
    return (
      '<div class="sumtile" title="' +
      esc(title) +
      '"><span class="k">' +
      esc(c.unit ? c.unit.charAt(0).toUpperCase() + c.unit.slice(1) : "Used") +
      " · " +
      esc(c.account) +
      '</span><span class="v">' +
      Math.round(+c.used || 0).toLocaleString("en-US") +
      ' <small>used</small></span><span class="s">No limit set</span></div>'
    );
  var f = Math.min(1, c.used / c.total),
    R = 22,
    C = 2 * Math.PI * R,
    hot = f >= 0.9 ? "var(--danger,#c0392b)" : f >= 0.75 ? "#d08a1d" : "var(--accent,#1F4E79)";
  var ring =
    '<svg width="58" height="58" viewBox="0 0 58 58" role="img" aria-label="' +
    Math.round(100 * f) +
    '% used"><circle cx="29" cy="29" r="' +
    R +
    '" fill="none" stroke="var(--border)" stroke-width="7"/>' +
    '<circle cx="29" cy="29" r="' +
    R +
    '" fill="none" stroke="' +
    hot +
    '" stroke-width="7" stroke-linecap="round" stroke-dasharray="' +
    (C * f).toFixed(1) +
    " " +
    C.toFixed(1) +
    '" transform="rotate(-90 29 29)"/>' +
    '<text x="29" y="30" text-anchor="middle" font-size="12" font-weight="700" fill="currentColor">' +
    Math.round(100 * (1 - f)) +
    '%</text><text x="29" y="41" text-anchor="middle" font-size="8" fill="currentColor" opacity=".7">free</text></svg>';
  return (
    '<div class="sumtile" title="' +
    esc(title) +
    '"><span class="k">Allocation · ' +
    esc(c.account) +
    '</span><span class="v ring">' +
    ring +
    "<span><b>" +
    num(c.free) +
    '</b> <small style="display:inline">free</small><small>' +
    num(c.used) +
    " used of " +
    num(c.total) +
    " " +
    esc(c.unit) +
    "</small></span></span></div>"
  );
}
function endedJobs(list) {
  /* jobs that ended in the last day: how they ended and, for a failed one, why */
  if (!list || !list.length) return "";
  return (
    '<section class="card ended"><h3>Ended in the last 24 hours</h3>' +
    list
      .map(function (j) {
        var why = (j.reason || [])
          .map(function (r) {
            return "<li>" + esc(r) + "</li>";
          })
          .join("");
        var end = j.end && !isNaN(Date.parse(j.end)) ? " · ended " + when(Date.parse(j.end)) : "";
        return (
          '<div class="row">' +
          badge(j.state) +
          '<div class="what"><b>' +
          esc(jobLabel(j)) +
          '</b> <span class="muted mono">#' +
          esc(j.id) +
          "</span>" +
          '<span class="muted"> · ' +
          esc(j.kind) +
          (j.node_count ? " · " + j.node_count + (j.node_count === 1 ? " node" : " nodes") : "") +
          end +
          "</span>" +
          (why ? '<ul class="why">' + why + "</ul>" : "") +
          "</div>" +
          (j.log
            ? '<button class="btn small" data-log="' +
              esc(j.id) +
              '" data-name="' +
              esc(jobLabel(j)) +
              '">' +
              ICON.log +
              "Logs</button>"
            : "") +
          "</div>"
        );
      })
      .join("") +
    "</section>"
  );
}
function jobCard(j) {
  if (j.kind === "serve" || j.kind === "eval") return serviceCard(j);
  var t = j.train || {},
    running = j.state === "RUNNING" || j.state === "COMPLETING";
  var base = "http://job-" + j.id + ".localhost:" + PORT + "/";
  var h =
    '<article class="card job" data-job-card="' +
    esc(j.id) +
    '"><div class="job-head">' +
    badge(j.state) +
    '<span class="job-name">' +
    esc(jobLabel(j)) +
    "</span>" +
    '<span class="muted mono">#' +
    esc(j.id) +
    '</span><div class="meta"><span class="chip">' +
    esc(j.partition) +
    "</span>" +
    '<span class="chip">' +
    j.node_count +
    (j.node_count === 1 ? " node" : " nodes") +
    (GPN ? " · " + GPN * j.node_count + " GPUs" : "") +
    "</span>" +
    (!running && j.reason ? '<span class="chip" title="Why the job waits">' + esc(j.reason) + "</span>" : "") +
    "</div></div>";
  h += etaLine(j);
  if (running) {
    var pr = t.progress,
      label;
    if (pr != null) {
      label =
        "<b>" +
        Math.round(pr * 100) +
        "%</b> · step " +
        t.step +
        " of " +
        t.max_steps +
        (t.eta_s != null ? " · about " + dur(t.eta_s) + " left" : "");
    } else if (t.step != null) {
      label = "step <b>" + t.step + "</b>";
    } else if (j.kind === "other") {
      label = "not started from ExaAI, so it reports no training progress";
    } /* a job of yours from another tool */
    else {
      label = '<span class="live-dot"></span>starting up – loading the model';
    }
    var used = j.limit_s ? Math.min(100, Math.round((100 * j.elapsed_s) / j.limit_s)) : null;
    /* One bar per meaning, each with its own label: training progress (only once there is a step to count), then the time limit. */
    h +=
      '<div class="progress"><div class="row"><span>' +
      label +
      "</span><span>" +
      (pr == null && t.step == null && j.kind !== "other" ? dur(j.elapsed_s) + " so far" : "") +
      "</span></div>" +
      (pr != null ? '<div class="bar"><i style="width:' + Math.round(100 * pr) + '%"></i></div>' : "") +
      (j.limit_s
        ? '<div class="row tl"><span>Time limit</span><span>' +
          dur(j.elapsed_s) +
          " of " +
          dur(j.limit_s) +
          "</span></div>" +
          '<div class="bar thin' +
          (used >= 85 ? " hot" : "") +
          '" title="Time limit used: ' +
          used +
          '%"><i style="width:' +
          used +
          '%"></i></div>'
        : "") +
      "</div>";
    var tl = [];
    if (t.loss != null) tl.push(tile("Loss", formatNumber(t.loss, 3)));
    if (t.eval_loss != null) tl.push(tile("Eval loss", formatNumber(t.eval_loss, 3)));
    if (t.eval_acc != null) tl.push(tile("Eval accuracy", formatNumber(100 * t.eval_acc, 1) + "<small> %</small>"));
    if (t.mfu != null) tl.push(tile("MFU", formatNumber(t.mfu, 1) + "<small> %</small>"));
    if (t.tok_s != null) tl.push(tile("Tokens / s", big(t.tok_s)));
    if (t.step_s != null) tl.push(tile("Step time", formatNumber(t.step_s, 1) + "<small> s</small>"));
    var er = (state.runs || []).filter(function (r) {
      return String(r.job) === String(j.id) && r.energy_kwh != null;
    })[0];
    if (er) tl.push(tile("GPU energy so far", formatEnergy(er.energy_kwh)));
    if (tl.length) h += '<div class="tiles">' + tl.join("") + "</div>";
    h += nodesHtml(j.nodes, j.id);
  }
  if (j.kind === "other") {
    /* not started from ExaAI: show it, but leave it to the tool that started it */
    return (
      h +
      '<div class="actions"><button class="btn" data-log="' +
      esc(j.id) +
      '" data-name="' +
      esc(jobLabel(j)) +
      '">' +
      ICON.log +
      "Logs</button></div></article>"
    );
  }
  if (!running) {
    return h + '<div class="actions" style="margin-top:12px">' + cancelBtn(j, "Cancel job") + "</div></article>";
  }
  h += '<div class="actions">';
  if (running) {
    h +=
      link(
        j.linked ? base : null,
        "Ray Dashboard",
        "ray",
        true,
        "Opens once the job's Ray head is up and the page has connected to it",
      ) +
      '<button class="btn" data-log="' +
      esc(j.id) +
      '" data-name="' +
      esc(jobLabel(j)) +
      '">' +
      ICON.log +
      "Logs</button>";
  }
  h +=
    link(j.run ? runUrl(j.run) : running ? MLFLOW : null, j.run ? "MLflow run" : "MLflow", "flask") +
    cancelBtn(j, "Cancel job", "end") +
    "</div></article>";
  return h;
}
function emptyJobs() {
  return '<div class="quiet"><div><b style="color:var(--text)">Nothing is running</b><div>Start a training run, or chat with or benchmark a model you trained.</div></div></div>';
}
