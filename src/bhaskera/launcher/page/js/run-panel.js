/* ---- side panel ---- */
function renderSide() {
  var s = state || {},
    d = JS.gpus || {},
    gp = {};
  (d.partitions || []).forEach(function (p) {
    gp[p.partition] = p;
  });
  var slots = {};
  (s.partitions || []).forEach(function (p) {
    slots[p.partition] = p;
  });
  var names = Object.keys(gp).filter(function (n) {
    return gp[n].up;
  });
  Object.keys(slots).forEach(function (n) {
    if (names.indexOf(n) < 0 && slots[n].max_submitted != null) names.push(n);
  });
  names.sort(function (a, b) {
    return ((gp[a] || {}).min_nodes || 1e9) - ((gp[b] || {}).min_nodes || 1e9) || a.localeCompare(b);
  }); /* smallest jobs first */
  var bad = s.bad_nodes || [],
    gpn = 0,
    free = 0,
    gpus = 0,
    fnodes = 0,
    name = "";
  names.forEach(function (n) {
    var g = gp[n];
    if (!g) return;
    if (g.gpus > gpus) {
      gpus = g.gpus;
      free = g.free_gpus;
      fnodes = g.free_nodes;
    }
    gpn = Math.max(gpn, g.gpus_per_node || 0);
    name = name || g.gpu_name || "";
  }); /* partitions share nodes: the largest one is the cluster */
  var mine =
    jrows()
      .filter(function (r) {
        return r.st === "running" || r.st === "serving";
      })
      .reduce(function (a, r) {
        return a + (r.nodes || 0);
      }, 0) * (gpn || 0);
  var tile = function (k, v, sub) {
    return (
      '<div class="sumtile"><span class="k">' +
      esc(k) +
      '</span><span class="v">' +
      v +
      '</span><span class="s">' +
      esc(sub) +
      "</span></div>"
    );
  };
  $("#clstats").innerHTML =
    (d.partitions
      ? tile(
          "GPUs free now",
          free.toLocaleString() + " <small>of " + gpus.toLocaleString() + "</small>",
          (name ? name + " · " : "") + (gpn ? gpn + " per node" : ""),
        )
      : "") +
    (d.partitions ? tile("Free nodes", fnodes.toLocaleString(), "Idle now") : "") +
    tile("GPUs your jobs use", String(mine), mine ? "Running jobs and endpoints" : "Nothing of yours is running") +
    tile("Faulty nodes", String(bad.length), bad.length ? "Skipped by new jobs" : "Every node passed its check");
  if (!names.length) {
    $("#cluster").innerHTML =
      '<div class="hempty">' + (d.partitions ? "No GPU partition found." : "Updating…") + "</div>";
  } else
    $("#cluster").innerHTML =
      '<table class="htable"><thead><tr><th>Partition</th><th class="num">Job size</th><th class="num">Time limit</th><th>Free nodes</th><th>Your jobs</th><th>Start now</th></tr></thead><tbody>' +
      names
        .map(function (n) {
          var g = gp[n],
            l = slots[n] || {},
            tot = g ? g.free_nodes + (g.reserved_nodes || 0) + g.busy_nodes + g.down_nodes : 0;
          var bar = g
            ? '<div class="clbar" title="' +
              g.free_nodes +
              " idle · " +
              (g.reserved_nodes || 0) +
              " reserved · " +
              g.busy_nodes +
              " busy · " +
              g.down_nodes +
              ' down"><i class="f" style="width:' +
              (100 * g.free_nodes) / Math.max(1, tot) +
              '%"></i><i class="b" style="width:' +
              (100 * g.busy_nodes) / Math.max(1, tot) +
              '%"></i><i class="d" style="width:' +
              (100 * g.down_nodes) / Math.max(1, tot) +
              '%"></i></div>'
            : "";
          var runFull = l.max_running != null && l.running >= l.max_running,
            subFull = l.max_submitted != null && l.submitted >= l.max_submitted,
            verdict;
          if (subFull) verdict = '<span class="muted">Your submitted slots are full</span>';
          else if (runFull) verdict = '<span class="muted">Queues: your running slots are full</span>';
          else if (g && g.max_nodes && g.free_nodes < (g.min_nodes || 1))
            verdict =
              '<span class="muted">Waits: ' + (g.min_nodes || 1) + " nodes needed, " + g.free_nodes + " free</span>";
          else if (g && g.free_nodes > 0) {
            var up = g.max_nodes ? Math.min(g.free_nodes, g.max_nodes) : g.free_nodes;
            verdict =
              '<b style="color:var(--ok)">' +
              (g.min_nodes > 1 ? g.min_nodes + "–" : "Up to ") +
              up +
              " node" +
              (up > 1 ? "s" : "") +
              " now</b>";
          } else verdict = '<span class="muted">Waits in the queue</span>';
          var jobs =
            l.max_submitted != null
              ? l.running +
                (l.max_running != null ? " of " + l.max_running : "") +
                " running · " +
                l.submitted +
                " of " +
                l.max_submitted +
                " submitted"
              : '<span class="muted">–</span>';
          var size =
            g && g.max_nodes
              ? (g.min_nodes > 1 ? g.min_nodes + "–" + g.max_nodes : "1–" + g.max_nodes) + " nodes"
              : "–";
          return (
            "<tr><td><b>" +
            esc(n) +
            '</b></td><td class="num">' +
            size +
            '</td><td class="num">' +
            (l.max_hours ? l.max_hours + " h" : "–") +
            "</td>" +
            "<td>" +
            (g
              ? '<div style="display:flex;align-items:center;gap:10px"><span style="min-width:72px">' +
                g.free_nodes +
                ' <span class="muted">of ' +
                tot +
                "</span></span>" +
                bar +
                "</div>"
              : '<span class="muted">–</span>') +
            "</td>" +
            "<td>" +
            jobs +
            "</td><td>" +
            verdict +
            "</td></tr>"
          );
        })
        .join("") +
      "</tbody></table>";
  $("#clnote").textContent = d.partitions ? "Free means idle now; it can change by the time a job is submitted" : "";
  $("#clbad").innerHTML = bad.length
    ? '<table class="htable"><thead><tr><th>Node</th><th>Found</th><th>Problem</th></tr></thead><tbody>' +
      bad
        .map(function (b) {
          return (
            '<tr><td class="mono">' +
            esc(b.host) +
            '</td><td class="muted" style="white-space:nowrap">' +
            ago(b.since) +
            '</td><td style="white-space:normal;line-height:20px">' +
            esc(b.reason) +
            "</td></tr>"
          );
        })
        .join("") +
      "</tbody></table>"
    : '<div class="hempty">None. Every job checks its nodes before it starts and remembers any that fail.</div>';
}
