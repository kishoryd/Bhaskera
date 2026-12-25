/* ---- compare benchmarked models ---- */
var compareSelection = {};
function evStats(r) {
  var sc = r.lm_scores || {},
    ks = Object.keys(sc),
    d = [],
    best = null,
    worst = null;
  ks.forEach(function (k) {
    var x = sc[k];
    if (x && x.tuned != null && x.base != null && !lowerBetter(k)) {
      var g = x.tuned - x.base;
      d.push(g);
      if (!best || g > best.d) best = { k: k, d: g, sig: x.sig };
      if (!worst || g < worst.d) worst = { k: k, d: g, sig: x.sig };
    }
  });
  return {
    n: ks.length,
    avg: d.length
      ? d.reduce(function (a, b) {
          return a + b;
        }, 0) / d.length
      : null,
    best: best,
    worst: d.length > 1 ? worst : null,
  };
}
/* a change in points: green or red only when the test says it is bigger than the noise (sig) */
function evChange(v, sig) {
  return v == null
    ? '<span class="muted">–</span>'
    : '<span class="' +
        (sig === true ? (v > 0 ? "evup" : "evdown") : "muted") +
        '">' +
        (v >= 0 ? "+" : "") +
        (100 * v).toFixed(1) +
        "</span>";
}
/* the Evaluation row's menu: the same actions as its side panel */
function evItems(r, reg) {
  var rid = esc(r.run_id),
    on = !!compareSelection[r.run_id],
    it = [],
    b = function (a, l) {
      return '<button class="btn small" ' + a + ">" + l + "</button>";
    };
  it.push(
    b(
      'data-cmp="' + rid + '" title="' + (on ? "Take it out of the comparison" : "Add it to the comparison") + '"',
      on ? "Stop comparing" : "Compare",
    ),
  );
  if (r.has_model)
    it.push(
      b('data-start="eval" data-run="' + rid + '"', "Benchmark again"),
      b('data-start="serve" data-run="' + rid + '"', "Chat"),
    );
  if (r.has_model && !reg.length) it.push(b('data-start="register" data-run="' + rid + '"', "Register model"));
  return it;
}
var EJF = { q: "", tab: "all" };
document.addEventListener("input", function (e) {
  if (e.target.id === "ejq") {
    EJF.q = e.target.value;
    renderEvJobs();
  }
});
document.addEventListener("click", function (e) {
  var b = e.target.closest && e.target.closest("#ejtabs [data-ejt]");
  if (b) {
    EJF.tab = b.getAttribute("data-ejt");
    renderEvJobs();
  }
});
/* evaluations still running or waiting (and ones that failed today): scores only appear in the table below once a job finishes */
function renderEvJobs() {
  var isEv = function (j) {
    return j.kind === "eval" || j.kind === "judge" || /^bhaskera-(eval|judge)-/.test(String(j.name || ""));
  };
  var s = state || {},
    rows = [],
    seen = {};
  (s.jobs || []).filter(isEv).forEach(function (j) {
    seen[j.id] = 1;
    var wait = j.state === "PENDING";
    rows.push({
      id: j.id,
      name: jobLabel(j),
      kind: /judge/.test(j.kind + j.name) ? "LLM judge" : "Benchmark",
      st: wait ? "queued" : "running",
      label: wait ? "Queued" : "Running",
      det: wait
        ? j.reason
          ? "Waiting: " + waitText(j.reason)
          : "Waiting for nodes"
        : "Running for " + hms(j.elapsed_s || 0) + (j.node_list ? " on " + j.node_list : ""),
    });
  });
  (s.ended || []).filter(isEv).forEach(function (j) {
    if (seen[j.id] || j.state === "COMPLETED") return;
    var c = j.state === "CANCELLED";
    rows.push({
      id: j.id,
      name: jobLabel(j),
      kind: /judge/.test(j.kind + j.name) ? "LLM judge" : "Benchmark",
      st: c ? "cancelled" : "failed",
      label: c ? "Cancelled" : "Failed",
      det:
        (c ? "Cancelled" : "Stopped with exit code " + String(j.exit_code || "").split(":")[0]) +
        (j.elapsed_s ? " after " + hms(j.elapsed_s) : ""),
    });
  });
  $("#evjobsec").hidden = !rows.length;
  $("#ejtb").hidden = rows.length <= 5 && !EJF.q && EJF.tab === "all";
  var cnt = { all: rows.length };
  rows.forEach(function (r) {
    cnt[r.st] = (cnt[r.st] || 0) + 1;
  });
  $("#ej-sub").textContent = ["running", "queued", "failed", "cancelled"]
    .filter(function (k) {
      return cnt[k];
    })
    .map(function (k) {
      return cnt[k] + " " + k;
    })
    .join(", ");
  $("#ejtabs").innerHTML = [
    ["all", "All"],
    ["running", "Running"],
    ["queued", "Queued"],
    ["failed", "Failed"],
    ["cancelled", "Cancelled"],
  ]
    .map(function (t) {
      return (
        '<button role="tab" data-ejt="' +
        t[0] +
        '" aria-selected="' +
        (EJF.tab === t[0]) +
        '" class="' +
        (EJF.tab === t[0] ? "on" : "") +
        '">' +
        t[1] +
        '<span class="n">' +
        (cnt[t[0]] || 0) +
        "</span></button>"
      );
    })
    .join("");
  var q = EJF.q.toLowerCase();
  rows = pageOf(
    "ej",
    rows.filter(function (r) {
      return (
        (EJF.tab === "all" || r.st === EJF.tab) &&
        (!q || (r.name + " " + r.id + " " + r.kind).toLowerCase().indexOf(q) >= 0)
      );
    }),
  );
  $("#evjobs").innerHTML =
    (rows.length
      ? ""
      : '<tr><td colspan="5" class="muted" style="text-align:center;padding:22px">Nothing matches the filter.</td></tr>') +
    rows
      .map(function (r) {
        return (
          '<tr data-evjob="' +
          esc(r.id) +
          '" style="cursor:pointer" title="Open this job"><td><span class="st">' +
          stIcon(r.st) +
          r.label +
          '</span></td><td><b style="font-weight:500">' +
          esc(r.name) +
          "</b></td><td>" +
          r.kind +
          '</td><td class="muted ell" title="' +
          esc(r.det) +
          '">' +
          esc(r.det) +
          "</td>" +
          jidCell(r.id) +
          "</tr>"
        );
      })
      .join("");
}
document.addEventListener("click", function (e) {
  var t = e.target.closest && e.target.closest("[data-evjob]");
  if (!t || e.target.closest("[data-jcp],summary,details")) return;
  var id = Number(t.getAttribute("data-evjob"));
  go("home");
  setTimeout(function () {
    jselect(id);
  }, 0);
});
/* two models from the start, so the comparison is never an empty box; after that the ticks are the user's */
var CMP_MAX = 4,
  cmpTouched = false,
  EVQ = "";
document.addEventListener("input", function (e) {
  if (e.target.id === "evq") {
    EVQ = e.target.value;
    PG.ev = 0;
    renderCompare();
  }
});
function testName(k) {
  return esc(k.replace(/_/g, " "));
}
function setHtml(el, h) {
  if (el._h !== h) {
    el._h = h;
    el.innerHTML = h;
  }
} /* the page redraws every few seconds: leave what has not changed */
function renderCompare() {
  renderEvJobs();
  var runs = (state.runs || [])
    .filter(function (r) {
      return r.lm_scores && Object.keys(r.lm_scores).length;
    })
    .sort(function (a, b) {
      return (b.started || 0) - (a.started || 0);
    });
  $("#evsec").hidden = !runs.length;
  $("#cmpempty").hidden = runs.length > 0;
  if (!runs.length) {
    $("#cmpsec").hidden = true;
    return;
  }
  if (!cmpTouched)
    runs.forEach(function (r, i) {
      compareSelection[r.run_id] = i < 2;
    });
  var reg = {};
  (regModels || []).forEach(function (m) {
    (m.refs || []).forEach(function (v) {
      (reg[v.run_id] = reg[v.run_id] || []).push(m.name + " v" + v.version);
    });
  });
  var q = EVQ.toLowerCase(),
    base = function (r) {
      return (
        String(r.model || "")
          .split("/")
          .filter(Boolean)
          .pop() || ""
      );
    };
  var hit = runs.filter(function (r) {
    return !q || (r.name + " " + base(r) + " " + (reg[r.run_id] || []).join(" ")).toLowerCase().indexOf(q) >= 0;
  });
  var one = function (x) {
    return x ? '<span class="evn">' + evChange(x.d, x.sig) + "</span>" + testName(x.k) : '<span class="muted">–</span>';
  };
  setHtml(
    $("#evrows"),
    pageOf("ev", hit)
      .map(function (r) {
        var st = evStats(r),
          rid = esc(r.run_id),
          sub = [base(r), (reg[r.run_id] || []).join(", ")].filter(Boolean).join(" · ");
        return (
          '<tr data-side="eval|' +
          rid +
          '"><td class="cb"><input type="checkbox" data-cmp="' +
          rid +
          '"' +
          (compareSelection[r.run_id] ? " checked" : "") +
          ' aria-label="Compare ' +
          esc(r.name) +
          '"></td><td><span class="two" style="font-weight:500">' +
          esc(r.name) +
          "</span>" +
          (sub ? '<span class="sb" title="' + esc(sub) + '">' + esc(sub) + "</span>" : "") +
          '</td><td class="num">' +
          st.n +
          '</td><td class="num">' +
          evChange(st.avg) +
          '</td><td class="ell">' +
          one(st.best) +
          '</td><td class="ell">' +
          one(st.worst) +
          "</td><td>" +
          (r.started ? ago(r.started) : "–") +
          '</td><td class="dact">' +
          rowActs([riaBtn("eye", "Open the scores", 'data-ropen="1"')], "", []) +
          "</td></tr>"
        );
      })
      .join("") ||
      '<tr><td colspan="8" class="muted" style="text-align:center;padding:22px">Nothing matches the filter.</td></tr>',
  );
  sideMark();
  if (RS && RS.key.indexOf("eval|") === 0) sideRefresh();
  var chosen = runs.filter(function (r) {
    return compareSelection[r.run_id];
  });
  $("#evhint").textContent = chosen.length
    ? chosen.length + " of up to " + CMP_MAX + " compared below"
    : "Tick models to compare them";
  $("#cmpsec").hidden = !chosen.length;
  if (!chosen.length) return;
  var keys = [];
  chosen.forEach(function (r) {
    Object.keys(r.lm_scores).forEach(function (k) {
      if (keys.indexOf(k) < 0) keys.push(k);
    });
  });
  keys.sort();
  var w = function (v) {
    return Math.max(0, Math.min(100, 100 * v)).toFixed(1) + "%";
  };
  $("#cmpsec").style.setProperty("--cmpw", 200 + chosen.length * 230 + "px");
  setHtml(
    $("#cmp"),
    '<div class="tw"><table><colgroup><col style="width:200px">' +
      chosen
        .map(function () {
          return "<col>";
        })
        .join("") +
      "</colgroup><thead><tr><th>Test</th>" +
      chosen
        .map(function (r) {
          return "<th>" + esc(r.name) + "<small>" + (base(r) ? "Base: " + esc(base(r)) : "&nbsp;") + "</small></th>";
        })
        .join("") +
      "</tr></thead><tbody>" +
      keys
        .map(function (k) {
          var low = lowerBetter(k),
            shown = function (x) {
              return x ? (x.tuned != null ? x.tuned : x.base) : null;
            },
            best = null;
          chosen.forEach(function (r) {
            var v = shown(r.lm_scores[k]);
            if (v != null && (best == null || (low ? v < best : v > best))) best = v;
          });
          return (
            "<tr><td>" +
            testName(k) +
            "</td>" +
            chosen
              .map(function (r) {
                var x = r.lm_scores[k] || {},
                  v = shown(x),
                  only = x.tuned == null; /* a base model benchmarked as it is */
                if (v == null) return '<td class="muted">Not tested</td>';
                return (
                  '<td><div class="cbar" title="' +
                  esc(r.name) +
                  ": " +
                  scoreText(k, v) +
                  (only ? " (base model)" : x.base != null ? ", base " + scoreText(k, x.base) : "") +
                  '"><div class="t">' +
                  (low ? "" : '<i style="width:' + w(v) + '"></i>') +
                  (!low && !only && x.base != null ? '<u style="left:' + w(x.base) + '"></u>' : "") +
                  "</div><b" +
                  (chosen.length > 1 && v === best ? ' class="hi"' : "") +
                  ">" +
                  scoreText(k, v) +
                  "</b>" +
                  (only ? "<span></span>" : scoreChange(k, x)) +
                  "</div></td>"
                );
              })
              .join("") +
            "</tr>"
          );
        })
        .join("") +
      "</tbody></table></div>",
  );
}
document.addEventListener("click", function (e) {
  var b = e.target.closest && e.target.closest("[data-cmp]");
  if (!b || !b.closest("#rpanel,#evrows")) return;
  closeRowMenus();
  var id = b.getAttribute("data-cmp"),
    panel = !!b.closest("#rpanel");
  cmpTouched = true;
  if (
    !compareSelection[id] &&
    Object.keys(compareSelection).filter(function (k) {
      return compareSelection[k];
    }).length >= CMP_MAX
  ) {
    if (b.type === "checkbox") b.checked = false;
    toast("Up to " + CMP_MAX + " models at once. Untick one first.");
    return;
  }
  compareSelection[id] = !compareSelection[id];
  renderCompare();
  if (panel) evDetails(id, true);
  else {
    var n = document.querySelector('#evrows [data-cmp="' + CSS.escape(id) + '"]');
    if (n) n.focus();
  }
});
