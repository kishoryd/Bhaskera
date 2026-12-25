/* ---- runs ---- */
function formatEnergy(v) {
  if (v == null) return "–";
  return v < 0.1
    ? formatNumber(v * 1000, 0) + "<small> Wh</small>"
    : formatNumber(v, v < 10 ? 2 : 1) + "<small> kWh</small>";
}
function renderRuns() {
  var rows = (state.runs || []).filter(function (r) {
    if (filter && r.status !== filter) return false;
    if (query && (r.name + " " + r.job + " " + (r.group || "")).toLowerCase().indexOf(query.toLowerCase()) < 0)
      return false;
    return true;
  });
  $("#runcount").textContent = rows.length;
  $("#runtools").hidden = (state.runs || []).length <= 6;
  Array.prototype.forEach.call($("#filter").querySelectorAll("button"), function (b) {
    var f = b.getAttribute("data-f");
    b.querySelector(".n").textContent = (state.runs || []).filter(function (r) {
      return !f || r.status === f;
    }).length;
  });
  var all = state.runs || [],
    hasEval = all.some(function (r) {
      return r.eval_loss != null;
    }),
    hasBench = all.some(function (r) {
      return r.lm_eval && Object.keys(r.lm_eval).length;
    }),
    hasEnergy = all.some(function (r) {
      return r.energy_kwh != null;
    });
  $("#runhead").innerHTML =
    "<tr>" +
    sth("r", "status", "Status") +
    sth("r", "name", "Run") +
    sth("r", "started", "Started") +
    sth("r", "secs", "Elapsed", "num", "How long the run has been training, or trained for") +
    (hasEval ? sth("r", "loss", "Eval loss", "num") : "") +
    (hasEnergy
      ? sth(
          "r",
          "kwh",
          "GPU energy",
          "num",
          "Energy the GPUs of the run used, worked out from the power they drew. CPUs, fans and the network are not counted.",
        )
      : "") +
    (hasBench ? "<th>Benchmarks</th>" : "") +
    '<th><span class="vh">Actions</span></th></tr>';
  var shown = pageOf("r", rows);
  $("#runs").innerHTML = rows.length
    ? shown
        .map(function (r) {
          var ic2 = [];
          if (r.has_model && r.status !== "RUNNING") {
            ic2.push(
              riaBtn("chat", "Chat with it", 'data-start="serve" data-run="' + esc(r.run_id) + '"'),
              riaBtn("eval", "Benchmark it", 'data-start="eval" data-run="' + esc(r.run_id) + '"'),
            );
          }
          if (r.status !== "RUNNING" || r.stale)
            ic2.push(riaBtn("trash", "Remove from the list", 'data-rm="' + esc(r.run_id) + '"', "rdel"));
          var act = rowActs(ic2, "r|" + r.run_id);
          return (
            '<tr data-side="run|' +
            esc(r.run_id) +
            '"><td>' +
            runBadge(r) +
            "</td><td>" +
            (PROXY && !(state.portal && state.portal.mlflow)
              ? '<span class="run">' + esc(r.name) + "</span>"
              : '<a class="run" href="' + esc(runUrl(r)) + '" target="_blank" rel="noopener">' + esc(r.name) + "</a>") +
            (r.group ? ' <span class="chip">' + esc(r.group) + "</span>" : "") +
            (r.dataset
              ? ' <span class="chip" title="The data this run trained on' +
                (r.dataset.status === "changed"
                  ? " (the files differed from the registered version when it started)"
                  : "") +
                '">' +
                esc(r.dataset.name) +
                " v" +
                esc(r.dataset.version) +
                (r.dataset.status === "changed" ? " ⚠" : "") +
                "</span>"
              : "") +
            "</td>" +
            '<td class="muted">' +
            ago(r.started) +
            '</td><td class="num">' +
            (r.duration_s != null ? dur(r.duration_s) : '<span class="muted">–</span>') +
            "</td>" +
            (hasEval ? '<td class="num">' + formatNumber(r.eval_loss, 3) + "</td>" : "") +
            (hasEnergy ? '<td class="num">' + formatEnergy(r.energy_kwh) + "</td>" : "") +
            (hasBench ? "<td>" + bench(r) + "</td>" : "") +
            '<td class="dact">' +
            act +
            "</td></tr>"
          );
        })
        .join("")
    : all.length
      ? emptyRow(9, "No runs match", "Clear the filter to see all of them.")
      : emptyRow(9, "No runs yet", "Use New training job to start one.");
  runFoot(rows, all);
  sideMark();
  if (RS && RS.key.indexOf("run|") === 0) sideRefresh();
}
var runShow = 10;
function runFoot(rows, all) {
  var f = $("#runfoot"),
    bad = all.filter(function (r) {
      return r.status === "FAILED" || r.status === "KILLED" || r.stale;
    }),
    h = "";
  h += '<span class="spacer"></span>';
  if (bad.length)
    h +=
      '<button class="btn small" data-clear="bad" data-ids="' +
      bad
        .map(function (r) {
          return r.run_id;
        })
        .join(",") +
      '" title="Take the failed, killed and stalled runs off the list (MLflow keeps them hidden)">Clear failed and stalled (' +
      bad.length +
      ")</button>";
  f.innerHTML = h;
  f.hidden = !h.replace(/<span class="spacer"><\/span>/, "");
}
function removeRuns(ids, btn) {
  if (btn) btn.disabled = true;
  postLaunch({ kind: "runs", action: "remove", runs: ids })
    .then(function (r) {
      if (!r.j || r.j.error) {
        toast((r.j && r.j.error) || "Could not remove those runs.");
        if (btn) btn.disabled = false;
        return;
      }
      var gone = {};
      ids.forEach(function (i) {
        gone[i] = 1;
      });
      (r.j.skipped || []).forEach(function (x) {
        delete gone[x.run_id];
      });
      state.runs = (state.runs || []).filter(function (x) {
        return !gone[x.run_id];
      });
      renderRuns();
      toast(
        "Removed " +
          r.j.removed +
          (r.j.removed === 1 ? " run" : " runs") +
          " from the list." +
          ((r.j.skipped || []).length
            ? " " + r.j.skipped.length + " could not be removed (" + r.j.skipped[0].reason + ")."
            : "") +
          " They are only hidden in MLflow.",
      );
      refresh();
    })
    .catch(function () {
      toast("The page could not reach the hub.");
      if (btn) btn.disabled = false;
    });
}
function runRmClick(e) {
  var b = e.target.closest("button[data-rm]");
  if (!b) return;
  if (b.getAttribute("data-sure") !== "1") {
    b.setAttribute("data-sure", "1");
    b.textContent = "Sure? Remove";
    setTimeout(function () {
      if (b.isConnected) {
        b.removeAttribute("data-sure");
        b.textContent = "Remove";
      }
    }, 4000);
    return;
  }
  removeRuns([b.getAttribute("data-rm")], b);
}
$("#runs").addEventListener("click", runRmClick);
$("#rpanel").addEventListener("click", runRmClick);
$("#runfoot").addEventListener("click", function (e) {
  var b = e.target.closest("button");
  if (!b) return;
  var m = b.getAttribute("data-rows");
  if (m) {
    runShow = m === "more" ? runShow + 10 : m === "all" ? 100000 : 10;
    renderRuns();
    return;
  }
  if (b.hasAttribute("data-clear")) {
    if (b.getAttribute("data-sure") !== "1") {
      b.setAttribute("data-sure", "1");
      var t = b.textContent;
      b.textContent = "Sure? " + t;
      setTimeout(function () {
        if (b.isConnected) renderRuns();
      }, 4000);
      return;
    }
    removeRuns(b.getAttribute("data-ids").split(","), b);
  }
});
