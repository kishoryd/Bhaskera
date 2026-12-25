var $ = function (s) {
  return document.querySelector(s);
};
var esc = function (s) {
  return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
    return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
  });
};
var PROXY = false;
var PORT = location.port || "8265";
var MLFLOW = PROXY ? "mlflow/" : "http://mlflow.localhost:" + PORT + "/";
var GITHUB = "https://github.com/CDACIndia/ExaAI";
var svg = function (d) {
  return (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">' +
    d +
    "</svg>"
  );
};
var ICON = {
  ray: svg(
    '<circle cx="12" cy="12" r="3"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3M5 5l2 2M17 17l2 2M19 5l-2 2M7 17l-2 2"/>',
  ),
  chart: svg('<path d="M3 3v18h18"/><path d="M7 15l4-5 3 3 5-7"/>'),
  log: svg('<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M7 9l3 3-3 3M13 15h4"/>'),
  flask: svg('<path d="M9 3h6M10 3v6l-5 9a2 2 0 0 0 2 3h10a2 2 0 0 0 2-3l-5-9V3"/>'),
  box: svg('<path d="M21 8l-9-5-9 5 9 5 9-5z"/><path d="M3 8v8l9 5 9-5V8M12 13v8"/>'),
  trace: svg('<path d="M3 6h10M7 12h14M5 18h8"/>'),
  book: svg('<path d="M4 5a2 2 0 0 1 2-2h13v16H6a2 2 0 0 0-2 2z"/><path d="M4 21V5"/>'),
  code: svg('<path d="M8 7l-5 5 5 5M16 7l5 5-5 5M14 4l-4 16"/>'),
  sun: svg(
    '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M2 12h2M20 12h2M5 5l1.5 1.5M17.5 17.5L19 19M19 5l-1.5 1.5M6.5 17.5L5 19"/>',
  ),
  moon: svg('<path d="M21 13A9 9 0 1 1 11 3a7 7 0 0 0 10 10z"/>'),
};
var GPN = null;
var state = null,
  filter = "",
  query = "",
  lastOk = 0,
  logJob = null,
  logTimer = null;

/* ---- theme ---- */
function isDark() {
  var t = document.documentElement.getAttribute("data-theme");
  return t ? t === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches;
}
function paintTheme() {
  var d = isDark(),
    b = $("#theme");
  if (!b.querySelector(".tsk")) b.innerHTML = '<span class="tst" aria-hidden="true"><span class="tsk"></span></span>';
  b.querySelector(".tsk").innerHTML = d ? ICON.moon : ICON.sun;
  b.setAttribute("aria-checked", d ? "true" : "false");
  b.title = d ? "Dark theme: switch to light" : "Light theme: switch to dark";
}
try {
  var saved = localStorage.getItem("bhaskera-theme");
  if (saved) document.documentElement.setAttribute("data-theme", saved);
} catch (e) {}
var askedTheme = (location.search.match(/[?&]theme=(light|dark)/) || [])[1];
if (askedTheme) document.documentElement.setAttribute("data-theme", askedTheme);
if (!document.documentElement.getAttribute("data-theme"))
  document.documentElement.setAttribute(
    "data-theme",
    window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light",
  );
$("#theme").addEventListener("click", function () {
  var next = isDark() ? "light" : "dark";
  function apply() {
    document.documentElement.setAttribute("data-theme", next);
    try {
      localStorage.setItem("bhaskera-theme", next);
    } catch (e) {}
    paintTheme();
  }
  /* The new theme wipes across the page in a circle that grows from this button. Browsers without view transitions, or set to
     reduce motion, switch at once. */
  if (
    !document.startViewTransition ||
    (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches)
  )
    return apply();
  var r = this.getBoundingClientRect(),
    x = r.left + r.width / 2,
    y = r.top + r.height / 2,
    end = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y));
  document
    .startViewTransition(apply)
    .ready.then(function () {
      document.documentElement.animate(
        { clipPath: ["circle(0px at " + x + "px " + y + "px)", "circle(" + end + "px at " + x + "px " + y + "px)"] },
        { duration: 500, easing: "cubic-bezier(.2,0,.38,.9)", pseudoElement: "::view-transition-new(root)" },
      );
    })
    .catch(function () {});
});
paintTheme();

/* ---- formatting ---- */
function dur(s) {
  if (s == null) return "–";
  s = Math.max(0, Math.round(s));
  var d = Math.floor(s / 86400),
    h = Math.floor((s % 86400) / 3600),
    m = Math.floor((s % 3600) / 60);
  if (d) return d + "d " + h + "h";
  if (h) return h + "h " + (m < 10 ? "0" : "") + m + "m";
  if (m) return m + " min";
  return s + " s";
}
function ago(ts) {
  if (!ts) return "–";
  var s = Date.now() / 1000 - ts;
  if (s < 60) return "just now";
  if (s < 3600) return Math.round(s / 60) + " min ago";
  if (s < 86400) return Math.round(s / 3600) + " h ago";
  return Math.round(s / 86400) + " d ago";
}
function formatNumber(v, d) {
  return v == null || isNaN(v) ? "–" : Number(v).toFixed(d == null ? 2 : d);
}
/* benchmark scores: accuracies are percent; where lower is better (perplexity, bits per byte, loss) the plain number */
function lowerBetter(k) {
  return /(^|_)(perplexity|loss|bits_per_byte|wer|ter)(_|$)/.test(k);
}
function scoreText(k, v) {
  return v == null ? "–" : lowerBetter(k) ? formatNumber(v, 2) : formatNumber(100 * v, 1);
}
/* the change against the base model, coloured only when it is bigger than twice the test's error margin */
function scoreChange(k, x) {
  if (!x || x.base == null || x.tuned == null) return '<span class="muted">–</span>';
  var d = x.tuned - x.base,
    good = lowerBetter(k) ? d < 0 : d > 0,
    tip =
      x.sig === true
        ? good
          ? "Better than the base model, by more than the noise"
          : "Worse than the base model, by more than the noise"
        : x.sig === false
          ? "Within the noise of this test: no clear change"
          : "This test gave no error margin, so the change may be noise";
  return (
    '<span class="' +
    (x.sig === true ? (good ? "evup" : "evdown") : "muted") +
    '" title="' +
    tip +
    '">' +
    (d >= 0 ? "+" : "") +
    (lowerBetter(k) ? formatNumber(d, 2) : formatNumber(100 * d, 1)) +
    "</span>"
  );
}
function big(v) {
  if (v == null) return "–";
  return v >= 1e6 ? (v / 1e6).toFixed(1) + "M" : v >= 1e3 ? (v / 1e3).toFixed(1) + "k" : String(Math.round(v));
}
function runBadge(r) {
  /* the run's state the way the Jobs list shows a job's: a small icon and a plain word */
  if (r.status === "RUNNING" && r.stale)
    return (
      '<span class="st" title="No new numbers for a while: the job has probably ended without closing the run">' +
      stIcon("cancelled") +
      "Stalled</span>"
    );
  var m = {
    RUNNING: ["running", "Running"],
    FINISHED: ["completed", "Completed"],
    FAILED: ["failed", "Failed"],
    KILLED: ["cancelled", "Cancelled"],
    SCHEDULED: ["queued", "Queued"],
  }[r.status] || ["cancelled", r.status || "–"];
  return '<span class="st">' + stIcon(m[0]) + esc(m[1]) + "</span>";
}
function badge(st) {
  var label =
    {
      RUNNING: "Running",
      FINISHED: "Completed",
      COMPLETED: "Completed",
      PENDING: "Queued",
      COMPLETING: "Finishing",
      FAILED: "Failed",
      KILLED: "Cancelled",
      CANCELLED: "Cancelled",
      TIMEOUT: "Time limit",
      NODE_FAIL: "Node failure",
      OUT_OF_MEMORY: "Out of memory",
    }[st] || st;
  var icon =
    {
      RUNNING: "running",
      FINISHED: "completed",
      COMPLETED: "completed",
      PENDING: "queued",
      COMPLETING: "running",
      SCHEDULED: "queued",
      FAILED: "failed",
      NODE_FAIL: "failed",
      OUT_OF_MEMORY: "failed",
      BOOT_FAIL: "failed",
    }[st] || "cancelled";
  return (
    '<span class="st">' + stIcon(icon) + esc(label) + "</span>"
  ); /* the same small icon and plain word everywhere */
}
/* The row's three-dot menu, as on the Jobs list: shown on hover, click it to see what can be done. */
var openRowMenu = null;
function rowMenu(key, items) {
  if (!items.length) return "";
  return (
    '<details class="rowmenu" data-menu-id="' +
    esc(key) +
    '"' +
    (openRowMenu === key ? " open" : "") +
    '><summary class="ovb" aria-label="Actions" aria-haspopup="menu">' +
    ic("over", "f") +
    '</summary><div class="rowmenu-list">' +
    items.join("") +
    "</div></details>"
  );
}
function placeRowMenu(d) {
  var sm = d.querySelector("summary").getBoundingClientRect(),
    l = d.querySelector(".rowmenu-list");
  l.style.visibility = "hidden";
  var h = l.offsetHeight,
    w = l.offsetWidth,
    top = sm.bottom + 4;
  if (top + h > window.innerHeight - 8) top = Math.max(8, sm.top - h - 4); // no room below: open upwards
  l.style.top = top + "px";
  l.style.left = Math.max(8, sm.right - w) + "px";
  l.style.visibility = "";
}
document.addEventListener(
  "toggle",
  function (e) {
    var d = e.target;
    if (!d.classList || !d.classList.contains("rowmenu")) return;
    if (d.open) {
      document.querySelectorAll(".rowmenu[open]").forEach(function (o) {
        if (o !== d) o.open = false;
      });
      openRowMenu = d.getAttribute("data-menu-id");
      placeRowMenu(d);
    } else if (openRowMenu === d.getAttribute("data-menu-id")) openRowMenu = null;
  },
  true,
);
// A table redraw (timers) recreates an open menu; put it back under its button.
new MutationObserver(function () {
  document.querySelectorAll(".rowmenu[open]").forEach(placeRowMenu);
}).observe(document.body, { childList: true, subtree: true });
function closeRowMenus() {
  document.querySelectorAll(".rowmenu[open]").forEach(function (o) {
    o.open = false;
  });
}
document.addEventListener("click", function (e) {
  var inside = e.target.closest && e.target.closest(".rowmenu");
  if (!inside) {
    closeRowMenus();
    return;
  }
  var b = e.target.closest("button");
  if (
    b &&
    !b.hasAttribute("data-rm") &&
    b.getAttribute("data-dv") !== "remove" &&
    b.getAttribute("data-dv") !== "delete" &&
    b.getAttribute("data-md") !== "remove"
  )
    setTimeout(closeRowMenus, 0); // "Remove" asks "Sure?" first, so its menu stays open
});
window.addEventListener("resize", closeRowMenus);
window.addEventListener("scroll", closeRowMenus, true);
function link(href, label, icon, primary, why) {
  if (PROXY && /\.localhost:/.test(href || "")) return "";
  return (
    '<a class="btn' +
    (primary ? " primary" : "") +
    '"' +
    (href
      ? ' href="' + esc(href) + '" target="_blank" rel="noopener"'
      : ' aria-disabled="true"' + (why ? ' title="' + esc(why) + '"' : "")) +
    ">" +
    ICON[icon] +
    esc(label) +
    "</a>"
  );
}
function tile(k, v) {
  return '<div class="tile"><div class="k">' + esc(k) + '</div><div class="v">' + v + "</div></div>";
}
function stat(k, v, sub) {
  return (
    '<div class="card stat"><div class="k">' +
    esc(k) +
    '</div><div class="v">' +
    esc(v == null ? "–" : v) +
    '</div><div class="s">' +
    esc(sub || "") +
    "</div></div>"
  );
}
function safe(u) {
  return /^https?:\/\//.test(u || "") ? u : "";
}
function bench(r) {
  var d = r.lm_eval || {},
    keys = Object.keys(d).filter(function (k) {
      return !lowerBetter(k);
    });
  if (!keys.length) return '<span class="muted">–</span>';
  var title = keys
    .map(function (k) {
      return k.replace(/_/g, " ") + ": " + (d[k] >= 0 ? "+" : "") + (100 * d[k]).toFixed(1) + " points";
    })
    .join("\n");
  var avg =
    keys.reduce(function (a, k) {
      return a + d[k];
    }, 0) / keys.length;
  return (
    '<span title="' +
    esc(title) +
    '">' +
    keys.length +
    (keys.length === 1 ? " test " : " tests ") +
    '<span class="muted">' +
    (avg >= 0 ? "+" : "") +
    (100 * avg).toFixed(1) +
    " pts</span></span>"
  );
}
function runUrl(r) {
  return MLFLOW + "#/experiments/" + r.experiment_id + "/runs/" + r.run_id;
}
/* MLflow, linked page by page so every part of it is one click away (MLflow 3 page addresses). */
function mlRun(r, tab) {
  return runUrl(r) + (tab ? "/" + tab : "");
} /* tab: model-metrics, system-metrics, artifacts */
function mlCompare(runs) {
  var ids = [],
    ex = [];
  runs.forEach(function (r) {
    ids.push(r.run_id);
    if (ex.indexOf(r.experiment_id) < 0) ex.push(r.experiment_id);
  });
  return (
    MLFLOW +
    "#/compare-runs?runs=" +
    encodeURIComponent(JSON.stringify(ids)) +
    "&experiments=" +
    encodeURIComponent(JSON.stringify(ex))
  );
}
/* One empty state for every table, as on the Jobs page: a short title, then what to do next */
function emptyRow(cols, title, body, cls) {
  return (
    "<tr" +
    (cls ? ' class="' + cls + '"' : "") +
    '><td colspan="' +
    cols +
    '" class="xempty"><b>' +
    title +
    "</b>" +
    (body || "") +
    "</td></tr>"
  );
}
