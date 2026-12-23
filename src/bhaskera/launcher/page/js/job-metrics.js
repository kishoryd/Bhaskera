/* Metrics tab: hardware charts of a running training job, read from its Prometheus (no Grafana page). The user picks the charts;
   the choice is kept in this browser. */
var MX = { cat: null, timer: null, mins: 30, data: {} };
var MX_COLORS = [
  "#0f62fe",
  "#8a3ffc",
  "#d12771",
  "#198038",
  "#b28600",
  "#007d79",
  "#fa4d56",
  "#002d9c",
  "#a56eff",
  "#ee5396",
];
function mxChosen() {
  try {
    var v = JSON.parse(localStorage.getItem("exaai.metrics") || "null");
    if (Array.isArray(v)) return v;
  } catch (e) {}
  return (MX.cat || [])
    .filter(function (c) {
      return c.default;
    })
    .map(function (c) {
      return c.key;
    });
}
function mxSave(v) {
  try {
    localStorage.setItem("exaai.metrics", JSON.stringify(v));
  } catch (e) {}
}
function jmetrics(r) {
  if (!MX.cat) {
    fetch("api/metrics?list=1", { cache: "no-store" })
      .then(function (x) {
        return x.json();
      })
      .then(function (d) {
        MX.cat = d.charts || [];
        if (JS.ptab === "Metrics") switchPanelTab("Metrics");
      });
    return '<div class="mxwrap"><p class="muted">Loading the chart list …</p></div>';
  }
  var on = mxChosen();
  var pick = MX.cat
    .map(function (c) {
      return (
        '<label class="mxpick"><input type="checkbox" data-mx="' +
        c.key +
        '"' +
        (on.indexOf(c.key) >= 0 ? " checked" : "") +
        "> " +
        esc(c.title) +
        "</label>"
      );
    })
    .join("");
  var rng = [
    [15, "15 min"],
    [30, "30 min"],
    [60, "1 h"],
    [360, "6 h"],
  ]
    .map(function (x) {
      return '<option value="' + x[0] + '"' + (MX.mins === x[0] ? " selected" : "") + ">" + x[1] + "</option>";
    })
    .join("");
  var charts = on
    .filter(function (k) {
      return MX.cat.some(function (c) {
        return c.key === k;
      });
    })
    .map(function (k) {
      return '<div class="mxchart" id="mx-' + k + '">' + mxDraw(MX.data[k], k) + "</div>";
    })
    .join("");
  return (
    '<div class="mxwrap"><div class="mxbar"><label>Last <select id="mx-mins">' +
    rng +
    '</select></label><details class="mxmenu"><summary>Charts (' +
    on.length +
    ')</summary><div class="mxlist">' +
    pick +
    "</div></details></div>" +
    (charts || '<p class="muted">No charts chosen. Add some from Charts.</p>') +
    '<p class="muted mxnote">From the job\'s Prometheus, every 30 s. Training loss and speed are in MLflow.</p></div>'
  );
}
function mxDraw(d, k) {
  var c = (MX.cat || []).filter(function (x) {
    return x.key === k;
  })[0] || { title: k, unit: "" };
  var head = '<div class="mxhead"><b>' + esc(c.title) + '</b><span class="muted">' + esc(c.unit) + "</span></div>";
  if (!d) return head + '<div class="muted mxempty">Loading …</div>';
  if (d.error) return head + '<div class="muted mxempty">' + esc(d.error) + "</div>";
  var ss = (d.series || []).filter(function (x) {
    return x.points.length;
  });
  if (!ss.length) return head + '<div class="muted mxempty">No data yet.</div>';
  var W = 600,
    H = 110,
    P = 3,
    t0 = Infinity,
    t1 = -Infinity,
    mx = 0;
  ss.forEach(function (x) {
    x.points.forEach(function (p) {
      if (p[0] < t0) t0 = p[0];
      if (p[0] > t1) t1 = p[0];
      if (p[1] > mx) mx = p[1];
    });
  });
  if (c.unit === "%") mx = Math.max(mx, 100);
  mx = mx || 1;
  var span = Math.max(t1 - t0, 1);
  var nice = function (v) {
    return v >= 100 ? Math.round(v) : Math.round(v * 10) / 10;
  };
  var lines = ss
    .map(function (x, i) {
      var pts = x.points
        .map(function (p) {
          return (((p[0] - t0) / span) * W).toFixed(1) + "," + (H - P - (p[1] / mx) * (H - 2 * P)).toFixed(1);
        })
        .join(" ");
      return (
        '<polyline fill="none" stroke="' +
        MX_COLORS[i % MX_COLORS.length] +
        '" stroke-width="2" vector-effect="non-scaling-stroke" stroke-linejoin="round" points="' +
        pts +
        '"><title>' +
        esc(x.name) +
        "</title></polyline>"
      );
    })
    .join("");
  var grid =
    [P, H / 2]
      .map(function (y) {
        return '<line x1="0" x2="' + W + '" y1="' + y + '" y2="' + y + '" class="mxgrid"/>';
      })
      .join("") +
    '<line x1="0" x2="' +
    W +
    '" y1="' +
    (H - P) +
    '" y2="' +
    (H - P) +
    '" class="mxaxis"/>';
  var hm = function (t) {
    var d = new Date(t * 1000);
    return ("0" + d.getHours()).slice(-2) + ":" + ("0" + d.getMinutes()).slice(-2);
  };
  var last = ss
    .map(function (x, i) {
      var v = x.points[x.points.length - 1][1];
      return (
        '<span class="mxkey" title="' +
        esc(x.name) +
        '"><i style="background:' +
        MX_COLORS[i % MX_COLORS.length] +
        '"></i><span class="nm">' +
        esc(x.name) +
        "</span><b>" +
        nice(v) +
        "</b></span>"
      );
    })
    .join("");
  return (
    head +
    '<div class="mxplot"><div class="mxy" aria-hidden="true"><span>' +
    nice(mx) +
    "</span><span>" +
    nice(mx / 2) +
    "</span><span>0</span></div>" +
    '<svg viewBox="0 0 ' +
    W +
    " " +
    H +
    '" preserveAspectRatio="none" class="mxsvg" role="img" aria-label="' +
    esc(c.title) +
    ", up to " +
    nice(mx) +
    " " +
    esc(c.unit) +
    '">' +
    grid +
    lines +
    "</svg>" +
    '<div class="mxx" aria-hidden="true"><span>' +
    hm(t0) +
    "</span><span>" +
    hm(t1) +
    '</span></div></div><div class="mxlegend">' +
    last +
    "</div>"
  );
}
function mxLoad() {
  var id = JS.sel;
  if (id == null || JS.ptab !== "Metrics" || !MX.cat) return;
  mxChosen().forEach(function (k) {
    fetch("api/metrics?job=" + encodeURIComponent(id) + "&key=" + k + "&mins=" + MX.mins, { cache: "no-store" })
      .then(function (x) {
        return x.json();
      })
      .then(function (d) {
        if (JS.sel !== id || JS.ptab !== "Metrics") return;
        MX.data[k] = d;
        var el = $("#mx-" + k);
        if (el) el.innerHTML = mxDraw(d, k);
      })
      .catch(function () {});
  });
}
function metricsTimer() {
  clearInterval(MX.timer);
  MX.timer = null;
  if (JS.ptab === "Metrics" && JS.sel != null) {
    MX.data = {};
    mxLoad();
    MX.timer = setInterval(mxLoad, 30000);
  }
}
document.addEventListener("change", function (e) {
  var t = e.target;
  if (!t || !t.closest || !t.closest("#panel")) return;
  if (t.id === "mx-mins") {
    MX.mins = parseInt(t.value, 10) || 30;
    MX.data = {};
    switchPanelTab("Metrics");
  } else if (t.getAttribute && t.getAttribute("data-mx")) {
    var k = t.getAttribute("data-mx"),
      v = mxChosen().filter(function (x) {
        return x !== k;
      });
    if (t.checked) v.push(k);
    v = MX.cat
      .map(function (c) {
        return c.key;
      })
      .filter(function (x) {
        return v.indexOf(x) >= 0;
      });
    mxSave(v);
    switchPanelTab("Metrics");
    var m = $("#panel .mxmenu");
    if (m) m.open = true;
  }
});
