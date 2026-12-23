/* ---- Jobs page (console design): table of running, queued and ended jobs, a details panel, the node map ---- */
var JS = {
  tab: "all",
  q: "",
  kinds: [],
  sort: { k: "id", dir: -1 },
  sel: null,
  checked: {},
  page: 0,
  ptab: "Summary",
  gpus: null,
  logFor: null,
  logLines: null,
  logTimer: null,
  batchArmed: 0,
  dismissed: null,
};

var JKIND = {
  train: "Fine-tuning",
  tokenize: "Data preparation",
  eval: "Benchmark",
  judge: "Judging",
  serve: "Endpoint",
  tool: "Tool",
  other: "Other job",
};
var JSTATE = {
  serving: { t: "Serving", o: 0 },
  running: { t: "Running", o: 1 },
  queued: { t: "Queued", o: 2 },
  failed: { t: "Failed", o: 3 },
  completed: { t: "Completed", o: 4 },
  cancelled: { t: "Cancelled", o: 5 },
};
var FAIL_LABEL = {
  TIMEOUT: "Time limit reached",
  NODE_FAIL: "A node failed",
  OUT_OF_MEMORY: "Out of memory",
  BOOT_FAIL: "A node did not start",
  PREEMPTED: "Preempted",
  DEADLINE: "Deadline passed",
};
var WAIT_REASON = {
  Resources: "the nodes it needs are busy",
  Priority: "other jobs are ahead of it",
  Dependency: "it waits for another job",
  QOSMaxJobsPerUserLimit: "you already run as many jobs as this partition allows",
  AssocGrpGRES: "your account's GPU limit is reached",
  ReqNodeNotAvail: "some nodes it asked for are not available",
  PartitionNodeLimit: "it asks for more nodes than the partition allows",
  BeginTime: "it starts at a set time",
};
try {
  JS.dismissed = sessionStorage.getItem("exaai-note-dismissed");
} catch (e) {}
function ic(n, cls) {
  return '<svg class="ic' + (cls ? " " + cls : "") + '" aria-hidden="true"><use href="#i-' + n + '"/></svg>';
}
/* A running job's time, counting on between refreshes: the seconds Slurm gave when the page last heard from the hub, plus the time since. */
function liveHms(sec, lim) {
  return (
    '<span data-el="' +
    (sec || 0) +
    '" data-at="' +
    (lastOk || Date.now()) +
    '"' +
    (lim ? ' data-lim="' + lim + '"' : "") +
    ">" +
    hms(sec) +
    "</span>"
  );
}
function tickTimes() {
  var now = Date.now();
  document.querySelectorAll("[data-el]").forEach(function (e) {
    var s = Number(e.getAttribute("data-el")) + (now - Number(e.getAttribute("data-at"))) / 1000,
      l = Number(e.getAttribute("data-lim")) || 0;
    if (l) s = Math.min(s, l);
    e.textContent = hms(s);
    var bar = e.closest(".blk") && e.closest(".blk").querySelector(".pbar[data-live] i");
    if (bar && l) bar.style.width = ((100 * s) / l).toFixed(1) + "%";
  });
}
function hms(s) {
  if (s == null) return "–";
  s = Math.max(0, Math.round(s));
  var h = Math.floor(s / 3600),
    m = Math.floor((s % 3600) / 60),
    x = s % 60;
  return h + ":" + String(m).padStart(2, "0") + ":" + String(x).padStart(2, "0");
}
function waitText(r) {
  return (
    WAIT_REASON[r] ||
    String(r || "")
      .replace(/([a-z])([A-Z])/g, "$1 $2")
      .toLowerCase()
  );
}
function jstate(j, ended) {
  if (!ended) return j.state === "PENDING" ? "queued" : j.kind === "serve" ? "serving" : "running";
  if (j.state === "TIMEOUT" && j.kind === "serve")
    return "completed"; /* an endpoint always ends at its time limit: that is its normal end */
  return j.state === "COMPLETED" ? "completed" : j.state === "CANCELLED" ? "cancelled" : "failed";
}
function plainWhy(x) {
  /* Slurm's "*** JOB n ON node CANCELLED AT t DUE TO ... ***" as a sentence */
  x = String(x || "");
  var m = x.match(/\*\*\*\s*JOB\s+\d+\s+ON\s+(\S+)\s+CANCELLED AT\s+(\S+)\s+DUE TO\s+([A-Z ]+?)\s*\*\*\*/);
  if (m) {
    var t = Date.parse(m[2]),
      w = isNaN(t) ? m[2] : when(t);
    return (
      {
        "TIME LIMIT": "Slurm stopped it on " + m[1] + " at " + w + " because it reached its time limit.",
        "NODE FAILURE": "Slurm stopped it at " + w + " because node " + m[1] + " failed.",
        PREEMPTION: "Slurm stopped it at " + w + " to make room for a higher-priority job.",
      }[m[3]] || "Slurm stopped it on " + m[1] + " at " + w + " (" + m[3].toLowerCase() + ")."
    );
  }
  return x
    .replace(/\bPROBLEM:\s*/g, "")
    .replace(/^\[[^\]]*\]\s*/, "")
    .replace(/^(slurmstepd:\s*)?error:\s*/i, "")
    .replace(/\*\*\*/g, "")
    .trim();
}
function runOf(id) {
  return (
    ((state && state.runs) || []).filter(function (r) {
      return String(r.job) === String(id);
    })[0] || null
  );
}
function jrows() {
  var s = state || {},
    out = [],
    seen = {};
  (s.jobs || []).forEach(function (j) {
    seen[j.id] = 1;
    out.push({
      id: Number(j.id),
      name: jobLabel(j),
      kind: JKIND[j.kind] || JKIND.other,
      k: j.kind || "other",
      st: jstate(j, false),
      secs: j.state === "PENDING" ? null : j.elapsed_s || 0,
      nodes: j.node_count || 0,
      part: j.partition || "",
      run: j.run || runOf(j.id),
      j: j,
      ended: false,
    });
  });
  (s.ended || []).forEach(function (j) {
    if (seen[j.id]) return;
    out.push({
      id: Number(j.id),
      name: jobLabel(j),
      kind: JKIND[j.kind] || JKIND.other,
      k: j.kind || "other",
      st: jstate(j, true),
      secs: j.elapsed_s > 0 ? j.elapsed_s : null,
      end: j.end && !isNaN(Date.parse(j.end)) ? Date.parse(j.end) : null,
      nodes: j.node_count || 0,
      part: j.partition || "",
      run: runOf(j.id),
      j: j,
      ended: true,
    });
  });
  /* A failure is resolved when a later job of the same name and kind finished, or is running or waiting
     (a restart, or the user starting it again). It stays in the list, but no longer raises the alarm. */
  out.forEach(function (r) {
    if (r.st !== "failed") return;
    var by = out
      .filter(function (o) {
        return o.id > r.id && o.k === r.k && o.name === r.name && /completed|running|queued|serving/.test(o.st);
      })
      .sort(function (a, b) {
        return a.id - b.id;
      })[0];
    if (by) r.fixed = by;
  });
  return out;
}
function jrow(id) {
  return (
    jrows().filter(function (r) {
      return r.id === id;
    })[0] || null
  );
}
function jsub(r) {
  var j = r.j,
    bits = [];
  if (r.fixed)
    bits.push("run again as #" + r.fixed.id + (r.fixed.st === "completed" ? ", completed" : ", " + r.fixed.st));
  if (r.run && r.run.name && r.run.name !== r.name) bits.push(r.run.name);
  if (j.serve && j.serve.model)
    bits.push(
      String(j.serve.model).split("/").filter(Boolean).pop() + (j.serve.adapter ? " + " + j.serve.adapter : ""),
    );
  if (r.part) bits.push(r.part);
  if (r.nodes) bits.push(r.nodes + (r.nodes === 1 ? " node" : " nodes") + (GPN ? " × " + GPN + " GPUs" : ""));
  if (r.ended && r.end) bits.push("ended " + when(r.end));
  return bits.join(" · ");
}
function jprog(r) {
  var t = r.j.train || {};
  if (t.max_steps && t.step != null)
    return {
      p: Math.min(1, t.step / t.max_steps),
      t: Number(t.step).toLocaleString("en-US") + " of " + Number(t.max_steps).toLocaleString("en-US") + " steps",
    };
  if (t.progress != null) return { p: t.progress, t: Math.round(100 * t.progress) + "% done" };
  if (r.st === "completed") return { p: 1, t: r.j.state === "TIMEOUT" ? "Ended at its time limit" : "Done" };
  return null;
}
/* Which stage a training job is in: 0 queued, 1 setting up, 2 training, 3 finishing, 4 done. null for other jobs and for
   jobs that ended without completing (their reason says more). The server reads the stage from the job log. */
var JSTEPS = ["Queued", "Setting up", "Training", "Finishing"];
function jstage(r) {
  if (r.k !== "train") return null;
  var t = r.j.train || {},
    p = jprog(r);
  if (r.st === "queued") return { i: 0, label: jstatus(r) };
  if (r.st === "completed") return { i: 4, label: "Done" };
  if (r.st !== "running") return null;
  var st = t.stage_stage || (t.step != null ? "training" : "setup");
  if (st === "finishing") return { i: 3, label: "Finishing: saving and closing" };
  if (st === "training")
    return {
      i: 2,
      label: t.stage_label && t.stage_label !== "training" ? "Training: " + t.stage_label : p ? p.t : "Training",
      p: p,
    };
  return { i: 1, label: "Setting up: " + (t.stage_label || "starting") };
}
function jstepsMini(g) {
  return (
    '<span class="jsm" role="img" aria-label="Stage ' +
    Math.min(4, g.i + 1) +
    " of 4: " +
    esc(JSTEPS[Math.min(3, g.i)]) +
    '">' +
    JSTEPS.map(function (n, k) {
      return '<i class="' + (k < g.i ? "d" : k === g.i ? "c" : "") + '" title="' + esc(n) + '"></i>';
    }).join("") +
    "</span>"
  );
}
function jstepsBig(g) {
  return (
    '<ol class="jsb">' +
    JSTEPS.map(function (n, k) {
      return '<li class="' + (k < g.i ? "d" : k === g.i ? "c" : "") + '"><i></i><span>' + esc(n) + "</span></li>";
    }).join("") +
    "</ol>" +
    (g.i < 4 ? '<p class="jsbl">' + esc(g.label) + "</p>" : "")
  );
}
function jstatus(r) {
  var j = r.j;
  if (r.st === "queued") return "Waiting: " + (j.reason ? waitText(j.reason) : "for nodes");
  if (r.st === "serving")
    return j.serve && j.serve.ready
      ? "Ready" +
          (j.serve.metrics && j.serve.metrics.requests != null ? " · " + j.serve.metrics.requests + " requests" : "")
      : "Loading the model";
  if (r.st === "failed")
    return FAIL_LABEL[j.state] || "Stopped with exit code " + String(j.exit_code || "?").split(":")[0];
  if (r.st === "cancelled") return "Cancelled";
  if ((r.st === "running" || r.st === "serving") && jstopping(j)) return "Stopping …";
  if (r.st === "running") return j.limit_s ? dur(j.elapsed_s) + " of " + dur(j.limit_s) + " time limit" : "Running";
  return "";
}
function stIcon(s) {
  if (s === "running")
    return '<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6" fill="var(--okc)"/><path d="M5.3 8.2l1.8 1.8 3.6-3.8" fill="none" stroke="#fff" stroke-width="1.5"/></svg>';
  if (s === "serving")
    return '<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6" fill="var(--ac)"/><path d="M6.5 5.3v5.4L11 8z" fill="#fff"/></svg>';
  if (s === "queued")
    return '<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="5.5" fill="none" stroke="var(--tx3)" stroke-width="1.5" stroke-dasharray="2.4 1.8"/></svg>';
  if (s === "failed")
    return '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 1.8l6.6 12H1.4z" fill="var(--badc)"/><path d="M8 6v3.6M8 11.2v.6" stroke="#fff" stroke-width="1.5"/></svg>';
  if (s === "completed")
    return '<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6" fill="none" stroke="var(--tx2)" stroke-width="1.5"/><path d="M5.3 8.2l1.8 1.8 3.6-3.8" fill="none" stroke="var(--tx2)" stroke-width="1.5"/></svg>';
  return '<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6" fill="none" stroke="var(--tx3)" stroke-width="1.5"/><path d="M4 12L12 4" stroke="var(--tx3)" stroke-width="1.5"/></svg>';
}
function stTag(s) {
  return '<span class="st">' + stIcon(s) + JSTATE[s].t + "</span>";
}
function jTag(r) {
  return (r.st === "running" || r.st === "serving") && jstopping(r.j)
    ? '<span class="st">' + stIcon("cancelled") + "Stopping</span>"
    : stTag(r.st);
}
function barStyle(r) {
  return r.st === "failed" ? "background:var(--badc)" : /completed|cancelled/.test(r.st) ? "background:var(--tx3)" : "";
}

/* the table */
var JTABS = [
  [
    "all",
    "All",
    function () {
      return true;
    },
  ],
  [
    "running",
    "Running",
    function (r) {
      return /running|serving/.test(r.st);
    },
  ],
  [
    "queued",
    "Queued",
    function (r) {
      return r.st === "queued";
    },
  ],
  [
    "completed",
    "Completed",
    function (r) {
      return r.st === "completed";
    },
  ],
  [
    "failed",
    "Failed",
    function (r) {
      return r.st === "failed";
    },
  ],
  [
    "cancelled",
    "Cancelled",
    function (r) {
      return r.st === "cancelled";
    },
  ],
];
function jvisible(rows) {
  var t = JTABS.filter(function (x) {
      return x[0] === JS.tab;
    })[0][2],
    q = JS.q.trim().toLowerCase();
  var r = (rows || jrows()).filter(function (x) {
    return (
      t(x) &&
      (!JS.kinds.length || JS.kinds.indexOf(x.kind) >= 0) &&
      (!q ||
        (x.name + " " + x.kind + " " + x.id + " " + x.part + " " + ((x.run && x.run.name) || ""))
          .toLowerCase()
          .indexOf(q) >= 0)
    );
  });
  var k = JS.sort.k,
    d = JS.sort.dir,
    val = function (x) {
      return k === "state" ? JSTATE[x.st].o : k === "secs" ? (x.secs == null ? -1 : x.secs) : x[k];
    };
  r.sort(function (a, b) {
    var x = val(a),
      y = val(b);
    return (x > y ? 1 : x < y ? -1 : 0) * d || b.id - a.id;
  });
  return r;
}
/* The selected filter's pill glides to the tab you pick. Lists rebuild their tabs on every refresh, so the pill starts where
   it last was (kept on the container) and slides from there. */
function cink(c) {
  if (!c || !c.isConnected) return;
  var on = c.querySelector("button.on,button[aria-selected=true]");
  if (!on || !on.offsetWidth) return;
  var i = c.querySelector(":scope>.cink"),
    x = on.offsetLeft,
    w = on.offsetWidth;
  var D = 220,
    now = performance.now();
  if (!i) {
    i = document.createElement("span");
    i.className = "cink";
    i.setAttribute("aria-hidden", "true");
    if (c._gw != null) {
      /* rebuilt mid-slide: carry on from where the pill is now */
      var p = c._t0 != null ? Math.min(1, (now - c._t0) / D) : 1,
        e = 1 - Math.pow(1 - p, 3),
        fx = c._fx + (c._gx - c._fx) * e,
        fw = c._fw + (c._gw - c._fw) * e;
      i.style.transition = "none";
      i.style.width = fw + "px";
      i.style.transform = "translateX(" + fx + "px)";
      c.insertBefore(i, c.firstChild);
      void i.offsetWidth;
      if (p < 1) {
        var left = Math.max(60, D * (1 - p));
        i.style.transition =
          "transform " + left + "ms cubic-bezier(.2,0,.38,.9),width " + left + "ms cubic-bezier(.2,0,.38,.9)";
        i.style.width = c._gw + "px";
        i.style.transform = "translateX(" + c._gx + "px)";
      } else i.style.transition = "";
    } else c.insertBefore(i, c.firstChild);
    c.classList.add("glide");
  }
  if (c._gx === x && c._gw === w && i.style.width) return;
  var cur = i.getBoundingClientRect(),
    base = c.getBoundingClientRect();
  c._fx = c._gx != null ? cur.left - base.left - c.clientLeft + c.scrollLeft : x;
  c._fw = c._gw != null ? cur.width : w;
  c._t0 = now;
  i.style.transition = "";
  c._gx = x;
  c._gw = w;
  i.style.width = w + "px";
  i.style.transform = "translateX(" + x + "px)";
}
/* Numbers on Home and Jobs roll like an odometer from the old value to the new one. The real text stays for screen readers. */
var ODO_SEL = "#k-run,#k-q,#k-f,#k-a,#sumrow .gv,.vnum",
  ODO_PREV = {};
function odoKey(el) {
  if (el.id) return el.id;
  var g = el.closest(".gl"),
    k = g && g.querySelector(".gk");
  return k ? "gl:" + k.firstChild.textContent : null;
}
function odoFill(el) {
  if (el._odo != null && el.innerHTML === el._odo) return;
  var key = odoKey(el),
    text = el.textContent,
    digits = (text.match(/\d/g) || []).join("");
  if (!key || !digits) return;
  var prev = ODO_PREV[key] != null ? ODO_PREV[key] : digits.replace(/\d/g, "0");
  ODO_PREV[key] = digits;
  var walk = document.createTreeWalker(el, NodeFilter.SHOW_TEXT),
    nodes = [],
    n;
  while ((n = walk.nextNode())) if (/\d/.test(n.nodeValue) && !n.parentNode.closest(".vh,small")) nodes.push(n);
  var idx = nodes.length ? (nodes[0].nodeValue.match(/\d/g) || []).length : 0,
    moves = [];
  if (!nodes.length) return;
  var t = nodes[0],
    frag = document.createDocumentFragment(),
    live = document.createElement("span");
  live.className = "vh";
  live.textContent = t.nodeValue;
  frag.appendChild(live);
  var shown = document.createElement("odo-w");
  shown.setAttribute("aria-hidden", "true");
  frag.appendChild(shown);
  var mine = (t.nodeValue.match(/\d/g) || []).join(""),
    j = mine.length,
    ws = t.nodeValue.match(/^(\s*)([\s\S]*?)(\s*)$/);
  if (ws[1]) frag.insertBefore(document.createTextNode(ws[1]), shown);
  if (ws[3]) frag.appendChild(document.createTextNode(ws[3])); /* spaces stay outside the box */
  ws[2].split("").forEach(function (ch) {
    if (!/\d/.test(ch)) {
      shown.appendChild(document.createTextNode(ch));
      return;
    }
    j--;
    var from = +(prev.charAt(prev.length - 1 - j) || 0),
      to = +ch,
      o = document.createElement("odo-d"),
      st = document.createElement("odo-s");
    for (var d = 0; d < 10; d++) {
      var i = document.createElement("i");
      i.textContent = d;
      st.appendChild(i);
    }
    st.style.transition = "none";
    st.style.transform = "translateY(" + -1.15 * from + "em)";
    o.appendChild(st);
    shown.appendChild(o);
    moves.push([st, to]);
  });
  t.parentNode.replaceChild(frag, t);
  void el.offsetWidth;
  moves.forEach(function (m) {
    m[0].style.transition = "";
    m[0].style.transform = "translateY(" + -1.15 * m[1] + "em)";
  });
  el._odo = el.innerHTML;
}
new MutationObserver(function (ms) {
  var seen = [];
  ms.forEach(function (m) {
    var t = m.target.nodeType === 1 ? m.target : m.target.parentNode;
    if (!t || !t.closest) return;
    var hit = t.closest(ODO_SEL);
    if (hit && seen.indexOf(hit) < 0) seen.push(hit);
    if (t.querySelectorAll)
      t.querySelectorAll(ODO_SEL).forEach(function (x) {
        if (seen.indexOf(x) < 0) seen.push(x);
      });
  });
  seen.forEach(odoFill);
}).observe(document.body, { subtree: true, childList: true, characterData: true });
/* Each list page remembers its search text and tab in this browser, and puts them back the next time the page is opened. */
var FSEARCH = ["q", "jq", "depq", "readyq", "ejq", "mq", "dq"];
function tabKey(b) {
  for (var i = 0; i < b.attributes.length; i++) {
    var a = b.attributes[i];
    if (/^data-/.test(a.name)) return [a.name, a.value];
  }
  return null;
}
document.addEventListener("input", function (e) {
  var t = e.target;
  if (t && FSEARCH.indexOf(t.id) >= 0) {
    try {
      localStorage.setItem("exa-fq-" + t.id, t.value);
    } catch (x) {}
  }
});
document.addEventListener("click", function (e) {
  var b = e.target.closest && e.target.closest(".tabs button"),
    c = b && b.closest(".tabs");
  if (!c || !c.id || !e.isTrusted) return;
  var k = tabKey(b);
  if (k) {
    try {
      localStorage.setItem("exa-ft-" + c.id, JSON.stringify(k));
    } catch (x) {}
  }
});
function restoreTab(c) {
  if (!c.id || c._restored || !c.querySelector("button")) return;
  c._restored = true;
  var k = null;
  try {
    k = JSON.parse(localStorage.getItem("exa-ft-" + c.id) || "null");
  } catch (x) {}
  if (!k) return;
  var b = c.querySelector("button[" + k[0] + '="' + String(k[1]).replace(/"/g, "") + '"]');
  if (b && !b.classList.contains("on")) b.click();
}
function restoreSearch() {
  if (restoreSearch.done) return;
  restoreSearch.done = true;
  FSEARCH.forEach(function (id) {
    var el = document.getElementById(id),
      v = null;
    try {
      v = localStorage.getItem("exa-fq-" + id);
    } catch (x) {}
    if (el && v) {
      el.value = v;
      el.dispatchEvent(new Event("input", { bubbles: true }));
    }
  });
}
(function () {
  var q = 0;
  function all() {
    q = 0;
    if (state) {
      restoreSearch();
      document.querySelectorAll(".tabs").forEach(restoreTab);
    }
    document.querySelectorAll(".tabs").forEach(cink);
  }
  function soon() {
    if (!q) q = requestAnimationFrame(all);
  }
  new MutationObserver(function (ms) {
    for (var k = 0; k < ms.length; k++) {
      var t = ms[k].target;
      if ((t.closest && t.closest(".tabs")) || (t.querySelector && t.querySelector(".tabs"))) {
        soon();
        return;
      }
    }
  }).observe(document.body, {
    subtree: true,
    childList: true,
    attributes: true,
    attributeFilter: ["class", "hidden", "aria-selected"],
  });
  window.addEventListener("resize", soon);
  soon();
})();
function drawTabs(rows) {
  $("#stabs").innerHTML = JTABS.map(function (t) {
    var n = rows.filter(t[2]).length;
    return (
      '<button role="tab" data-t="' +
      t[0] +
      '" aria-selected="' +
      (JS.tab === t[0]) +
      '" class="' +
      (JS.tab === t[0] ? "on" : "") +
      '">' +
      t[1] +
      '<span class="n">' +
      n +
      "</span></button>"
    );
  }).join("");
  cink($("#stabs"));
}
function setTab(t) {
  JS.tab = t;
  JS.page = 0;
  drawJobs(true);
}
function drawJobs(anim) {
  var all = jrows(),
    r = jvisible(all),
    pages = Math.max(1, Math.ceil(r.length / pgSize("j")));
  if (JS.page >= pages) JS.page = pages - 1;
  var from = JS.page * pgSize("j"),
    part = r.slice(from, from + pgSize("j"));
  drawTabs(all);
  $("#rows").innerHTML = part.length
    ? part
        .map(function (x, i) {
          var p = jprog(x),
            chk = !!JS.checked[x.id];
          var g = jstage(x);
          var prog =
            g && g.i < 4
              ? '<div class="prog">' +
                (g.i === 2 && p
                  ? '<div class="meter"><i style="width:' + (p.p * 100).toFixed(1) + "%;" + barStyle(x) + '"></i></div>'
                  : "") +
                '<span class="ell" title="' +
                esc(g.label) +
                '">' +
                esc(g.i === 2 && p ? p.t : g.label) +
                "</span></div>"
              : p
                ? '<div class="prog"><div class="meter"><i style="width:' +
                  (p.p * 100).toFixed(1) +
                  "%;" +
                  barStyle(x) +
                  '"></i></div><span>' +
                  esc(p.t) +
                  "</span></div>"
                : '<span class="sb">' + esc(jstatus(x)) + "</span>";
          return (
            '<tr data-id="' +
            x.id +
            '" class="' +
            (JS.sel === x.id ? "on " : "") +
            (anim ? "in" : "") +
            '" style="' +
            (anim ? "animation-delay:" + Math.min(i * 18, 180) + "ms" : "") +
            '" aria-selected="' +
            (JS.sel === x.id) +
            '">' +
            '<td class="cb"><input type="checkbox" data-c="' +
            x.id +
            '" aria-label="Select ' +
            esc(x.name) +
            '"' +
            (chk ? " checked" : "") +
            "></td>" +
            '<td class="c-status">' +
            jTag(x) +
            "</td>" +
            '<td class="c-name"><span class="nm">' +
            esc(x.name) +
            '</span><span class="sb" title="' +
            esc(jsub(x)) +
            '">' +
            esc(jsub(x)) +
            "</span></td>" +
            '<td class="c-kind">' +
            esc(x.kind) +
            "</td>" +
            '<td class="c-prog">' +
            prog +
            "</td>" +
            '<td class="r mono">' +
            (x.secs == null ? "–" : hms(x.secs)) +
            "</td>" +
            '<td class="jidc">' +
            x.id +
            '<button type="button" class="jdel jcp" data-jcp="' +
            x.id +
            '" aria-label="Copy job ID ' +
            x.id +
            '" title="Copy job ID">' +
            ic("copy") +
            "</button>" +
            (/running|serving|queued/.test(x.st)
              ? '<span class="jdel0"></span>'
              : '<button type="button" class="jdel" data-jdel="' +
                x.id +
                '" aria-label="Remove job ' +
                x.id +
                ' from the list" title="Remove from the list. Its log, files and MLflow run stay.">' +
                ic("trash") +
                "</button>") +
            "</td>" +
            "</tr>"
          );
        })
        .join("")
    : '<tr><td colspan="7" class="xempty">' +
      (all.length
        ? "<b>No jobs match</b>Clear the filter or pick another tab."
        : "<b>No jobs yet</b>Start one from Training, Datasets or Evaluation. Jobs from the last 24 hours are listed here.") +
      "</td></tr>";
  $("#pgz").innerHTML = pgSel("j");
  $("#pgc").textContent = r.length
    ? from + 1 + "–" + (from + part.length) + " of " + r.length + (r.length === 1 ? " item" : " items")
    : "0 items";
  $("#pgn").textContent = JS.page + 1 + " of " + pages + (pages === 1 ? " page" : " pages");
  $("#pgprev").disabled = JS.page === 0;
  $("#pgnext").disabled = JS.page >= pages - 1;
  $("#pgprev").closest(".pg").hidden = pages < 2;
  pgFit();
  syncChecks(r);
  document.querySelectorAll("#jobs th.sortable").forEach(function (th) {
    if (th.getAttribute("data-k") === JS.sort.k)
      th.setAttribute("aria-sort", JS.sort.dir > 0 ? "ascending" : "descending");
    else th.removeAttribute("aria-sort");
  });
}
function syncChecks(r) {
  r = r || jvisible();
  var ids = r.map(function (x) {
      return x.id;
    }),
    live = {};
  jrows().forEach(function (x) {
    live[x.id] = 1;
  });
  Object.keys(JS.checked).forEach(function (k) {
    if (!live[k]) delete JS.checked[k];
  });
  var n = ids.filter(function (i) {
      return JS.checked[i];
    }).length,
    all = $("#cball");
  all.checked = n > 0 && n === ids.length;
  all.indeterminate = n > 0 && n < ids.length;
  var c = Object.keys(JS.checked).filter(function (k) {
    return JS.checked[k];
  }).length;
  $("#batch").classList.toggle("on", c > 0);
  if (c) {
    $("#bcnt").textContent = c + (c === 1 ? " item" : " items") + " selected";
  } else JS.batchArmed = 0;
  $("#b-bcancel").textContent = JS.batchArmed && Date.now() < JS.batchArmed ? "Click again to cancel" : "Cancel jobs";
}
function markSel() {
  document.querySelectorAll("#rows tr[data-id]").forEach(function (tr) {
    var on = Number(tr.getAttribute("data-id")) === JS.sel;
    tr.classList.toggle("on", on);
    tr.setAttribute("aria-selected", on);
  });
}
