/* ---- Home charts, drawn as plain SVG from the runs the page already has ---- */
var MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
function vDay(d) {
  return MON[d.getMonth()] + " " + d.getDate();
}
function vNice(m) {
  if (m <= 4) return Math.max(1, Math.ceil(m));
  var p = Math.pow(10, Math.floor(Math.log10(m))),
    f = m / p;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * p;
}
function vTip(card, html, x, y) {
  var t = card.querySelector(".vtip");
  if (!html) {
    if (t) t.remove();
    return;
  }
  if (!t) {
    t = document.createElement("div");
    t.className = "vtip";
    card.appendChild(t);
  }
  t.innerHTML = html;
  var cw = card.clientWidth,
    tw = t.offsetWidth;
  t.style.left = Math.max(8, Math.min(cw - tw - 8, x - tw / 2)) + "px";
  t.style.top = Math.max(8, y - t.offsetHeight - 12) + "px";
}
function vBarPath(x, y, w, h) {
  var r = Math.min(4, w / 2, h);
  return (
    "M" +
    x +
    "," +
    (y + h) +
    "V" +
    (y + r) +
    "Q" +
    x +
    "," +
    y +
    " " +
    (x + r) +
    "," +
    y +
    "H" +
    (x + w - r) +
    "Q" +
    (x + w) +
    "," +
    y +
    " " +
    (x + w) +
    "," +
    (y + r) +
    "V" +
    (y + h) +
    "Z"
  );
}
function vH(el) {
  var h = el.clientHeight - 24;
  return h >= 100 ? Math.min(h, 520) : 180;
}
function drawActivity(runs) {
  var el = $("#v-act");
  if (!el || !el.clientWidth) return;
  var today = new Date();
  today.setHours(0, 0, 0, 0);
  var days = [];
  for (var i = 29; i >= 0; i--) {
    var d = new Date(today);
    d.setDate(d.getDate() - i);
    days.push({ d: d, n: 0, ok: 0, bad: 0, live: 0 });
  }
  var t0 = days[0].d.getTime();
  runs.forEach(function (r) {
    if (!r.started) return;
    var k = Math.floor((r.started * 1000 - t0) / 86400000);
    if (k < 0 || k > 29) return;
    var x = days[k];
    x.n++;
    if (r.status === "FINISHED") x.ok++;
    else if (r.status === "FAILED" || r.status === "KILLED") x.bad++;
    else x.live++;
  });
  var total = days.reduce(function (a, x) {
    return a + x.n;
  }, 0);
  $("#v-act-n").innerHTML = total + "<small>" + (total === 1 ? "run" : "runs") + "</small>";
  if (!total) {
    el.innerHTML = '<div class="empty">No runs started in the last 30 days.</div>';
    return;
  }
  var W = el.clientWidth - 48,
    H = vH(el),
    L = 28,
    B = 22,
    T = 8,
    pw = W - L,
    ph = H - B - T,
    max = vNice(
      Math.max.apply(
        null,
        days.map(function (x) {
          return x.n;
        }),
      ),
    ),
    band = pw / 30,
    bw = Math.max(2, Math.min(16, band - 2));
  var y = function (v) {
    return T + ph - (ph * v) / max;
  };
  var g = [0, max / 2, max]
    .filter(function (v, i, a) {
      return i === 0 || v !== a[i - 1];
    })
    .map(function (v) {
      return (
        '<line class="grid" x1="' +
        L +
        '" x2="' +
        W +
        '" y1="' +
        y(v) +
        '" y2="' +
        y(v) +
        '"/><text class="axis" x="' +
        (L - 8) +
        '" y="' +
        (y(v) + 4) +
        '" text-anchor="end">' +
        (v % 1 ? v.toFixed(1) : v) +
        "</text>"
      );
    })
    .join("");
  var bars = days
    .map(function (x, i) {
      var cx = L + band * i + band / 2,
        h = (ph * x.n) / max;
      return (
        '<g data-i="' +
        i +
        '"><rect class="hit" x="' +
        (L + band * i) +
        '" y="' +
        T +
        '" width="' +
        band +
        '" height="' +
        ph +
        '"/>' +
        (x.n ? '<path class="bar" d="' + vBarPath(cx - bw / 2, y(x.n), bw, h) + '"/>' : "") +
        "</g>"
      );
    })
    .join("");
  var xl = days
    .map(function (x, i) {
      return i % 7 === 2 || i === 29
        ? '<text class="axis" x="' +
            (L + band * i + band / 2) +
            '" y="' +
            (H - 4) +
            '" text-anchor="middle">' +
            (i === 29 ? "Today" : vDay(x.d)) +
            "</text>"
        : "";
    })
    .join("");
  el.innerHTML =
    '<svg viewBox="0 0 ' +
    W +
    " " +
    H +
    '" height="' +
    H +
    '" role="img" aria-label="Runs started per day over the last 30 days, ' +
    total +
    ' in all">' +
    g +
    bars +
    xl +
    "</svg>" +
    '<table class="vh"><caption>Runs started per day</caption><tr><th>Day</th><th>Runs</th><th>Finished</th><th>Failed</th></tr>' +
    days
      .filter(function (x) {
        return x.n;
      })
      .map(function (x) {
        return "<tr><td>" + vDay(x.d) + "</td><td>" + x.n + "</td><td>" + x.ok + "</td><td>" + x.bad + "</td></tr>";
      })
      .join("") +
    "</table>";
  el.onmousemove = function (e) {
    var gg = e.target.closest && e.target.closest("g[data-i]"),
      card = el.closest(".vcard");
    el.querySelectorAll("g.on").forEach(function (o) {
      o.classList.remove("on");
    });
    if (!gg) {
      vTip(card, null);
      return;
    }
    gg.classList.add("on");
    var x = days[+gg.getAttribute("data-i")],
      rc = card.getBoundingClientRect(),
      br = gg.getBoundingClientRect();
    vTip(
      card,
      "<b>" +
        vDay(x.d) +
        "</b><br>" +
        (x.n
          ? x.n +
            (x.n === 1 ? " run" : " runs") +
            "<br><span>" +
            [
              x.ok ? x.ok + " finished" : "",
              x.bad ? x.bad + " failed or stopped" : "",
              x.live ? x.live + " running" : "",
            ]
              .filter(Boolean)
              .join(" · ") +
            "</span>"
          : "<span>No runs</span>"),
      br.left - rc.left + br.width / 2,
      br.top - rc.top + el.querySelector("svg").getBoundingClientRect().height * 0.1,
    );
  };
  el.onmouseleave = function () {
    el.querySelectorAll("g.on").forEach(function (o) {
      o.classList.remove("on");
    });
    vTip(el.closest(".vcard"), null);
  };
}
document.addEventListener("change", function (e) {
  if (e.target && e.target.id === "v-loss-m") {
    try {
      localStorage.setItem("exa-lossm", e.target.value);
    } catch (x) {}
    drawHomeCharts();
  }
});
function drawLoss(runs) {
  var el = $("#v-loss");
  if (!el || !el.clientWidth) return;
  var done = runs.filter(function (r) {
    return r.status === "FINISHED" && r.eval_loss != null && isFinite(+r.eval_loss) && r.started;
  });
  /* eval loss only compares within one model: pick which one (default: the model of the latest finished run) */
  var ms = [];
  done
    .slice()
    .sort(function (a, b) {
      return b.started - a.started;
    })
    .forEach(function (r) {
      var m = r.model || "Other";
      if (ms.indexOf(m) < 0) ms.push(m);
    });
  var pick = "";
  try {
    pick = localStorage.getItem("exa-lossm") || "";
  } catch (e) {}
  if (ms.indexOf(pick) < 0) pick = ms[0] || "";
  var sel = $("#v-loss-m");
  if (sel) {
    sel.hidden = ms.length < 2;
    var oh = ms
      .map(function (m) {
        return "<option>" + esc(m) + "</option>";
      })
      .join("");
    if (sel.getAttribute("data-h") !== oh) {
      sel.innerHTML = oh;
      sel.setAttribute("data-h", oh);
    }
    if (sel.value !== pick) sel.value = pick;
  }
  var pts = done
    .filter(function (r) {
      return ms.length < 2 || (r.model || "Other") === pick;
    })
    .map(function (r) {
      return { t: r.started, v: +r.eval_loss, r: r };
    })
    .sort(function (a, b) {
      return a.t - b.t;
    })
    .slice(-60);
  var best = pts.length
    ? Math.min.apply(
        null,
        pts.map(function (p) {
          return p.v;
        }),
      )
    : null;
  $("#v-loss-n").innerHTML = best != null ? formatNumber(best, 3) + "<small>best</small>" : "";
  if (pts.length < 2) {
    el.innerHTML =
      '<div class="empty">' +
      (pts.length
        ? "One finished run so far. The trend shows after the second."
        : "Eval loss shows here once runs finish with a validation split.") +
      "</div>";
    return;
  }
  var W = el.clientWidth - 48,
    H = vH(el),
    L = 48,
    R = 72,
    B = 22,
    T = 12,
    pw = W - L - R,
    ph = H - B - T;
  var lo = Math.min.apply(
      null,
      pts.map(function (p) {
        return p.v;
      }),
    ),
    hi = Math.max.apply(
      null,
      pts.map(function (p) {
        return p.v;
      }),
    ),
    pad = (hi - lo) * 0.12 || lo * 0.05 || 0.1;
  lo = Math.max(0, lo - pad);
  hi = hi + pad;
  var t0 = pts[0].t,
    t1 = pts[pts.length - 1].t,
    span = Math.max(1, t1 - t0);
  var x = function (t) {
      return L + (pw * (t - t0)) / span;
    },
    y = function (v) {
      return T + ph - (ph * (v - lo)) / (hi - lo);
    };
  var dp = Math.min(
    4,
    Math.max(2, Math.ceil(-Math.log10((hi - lo) / 2 || 1))),
  ); /* enough decimals that the three labels differ */
  var ticks = [lo, (lo + hi) / 2, hi]
    .map(function (v) {
      return (
        '<line class="grid" x1="' +
        L +
        '" x2="' +
        (L + pw) +
        '" y1="' +
        y(v) +
        '" y2="' +
        y(v) +
        '"/><text class="axis" x="' +
        (L - 8) +
        '" y="' +
        (y(v) + 4) +
        '" text-anchor="end">' +
        formatNumber(v, dp) +
        "</text>"
      );
    })
    .join("");
  var run = Infinity,
    step = "";
  pts.forEach(function (p, i) {
    var nb = Math.min(run, p.v);
    step += i ? "H" + x(p.t) + "V" + y(nb) : "M" + x(p.t) + "," + y(nb);
    run = nb;
  });
  step += "H" + (L + pw);
  var dots = pts
    .map(function (p, i) {
      return (
        '<g data-i="' +
        i +
        '"><circle class="hit" cx="' +
        x(p.t) +
        '" cy="' +
        y(p.v) +
        '" r="11"/><circle class="dot" cx="' +
        x(p.t) +
        '" cy="' +
        y(p.v) +
        '" r="4"/></g>'
      );
    })
    .join("");
  var d0 = new Date(t0 * 1000),
    d1 = new Date(t1 * 1000);
  el.innerHTML =
    '<svg viewBox="0 0 ' +
    W +
    " " +
    H +
    '" height="' +
    H +
    '" role="img" aria-label="Eval loss of ' +
    pts.length +
    " finished runs over time; best " +
    formatNumber(best, 3) +
    '">' +
    ticks +
    '<path class="best" d="' +
    step +
    '"/><text class="lbl" x="' +
    (L + pw + 8) +
    '" y="' +
    (y(run) + 4) +
    '">best ' +
    formatNumber(run, 3) +
    "</text>" +
    dots +
    '<text class="axis" x="' +
    L +
    '" y="' +
    (H - 4) +
    '">' +
    vDay(d0) +
    '</text><text class="axis" x="' +
    (L + pw) +
    '" y="' +
    (H - 4) +
    '" text-anchor="end">' +
    vDay(d1) +
    "</text></svg>" +
    '<table class="vh"><caption>Eval loss of finished runs</caption><tr><th>Run</th><th>Started</th><th>Eval loss</th></tr>' +
    pts
      .map(function (p) {
        return (
          "<tr><td>" +
          esc(p.r.name) +
          "</td><td>" +
          vDay(new Date(p.t * 1000)) +
          "</td><td>" +
          formatNumber(p.v, 3) +
          "</td></tr>"
        );
      })
      .join("") +
    "</table>";
  el.onmousemove = function (e) {
    var gg = e.target.closest && e.target.closest("g[data-i]"),
      card = el.closest(".vcard");
    el.querySelectorAll("g.on").forEach(function (o) {
      o.classList.remove("on");
    });
    if (!gg) {
      vTip(card, null);
      return;
    }
    gg.classList.add("on");
    var p = pts[+gg.getAttribute("data-i")],
      rc = card.getBoundingClientRect(),
      br = gg.querySelector(".dot").getBoundingClientRect();
    vTip(
      card,
      "<b>" +
        esc(p.r.name) +
        "</b><br>eval loss " +
        formatNumber(p.v, 3) +
        "<br><span>" +
        vDay(new Date(p.t * 1000)) +
        (p.r.dataset && p.r.dataset.name ? " · " + esc(p.r.dataset.name) : "") +
        "</span>",
      br.left - rc.left + br.width / 2,
      br.top - rc.top,
    );
  };
  el.onmouseleave = function () {
    el.querySelectorAll("g.on").forEach(function (o) {
      o.classList.remove("on");
    });
    vTip(el.closest(".vcard"), null);
  };
  el.onclick = function (e) {
    var gg = e.target.closest && e.target.closest("g[data-i]");
    if (gg) {
      var p = pts[+gg.getAttribute("data-i")];
      go("train");
      runDetails(p.r.run_id);
    }
  };
}
function drawHomeCharts() {
  var runs = (state && state.runs) || [];
  try {
    drawActivity(runs);
    drawLoss(runs);
  } catch (e) {}
}
window.addEventListener("resize", function () {
  clearTimeout(drawHomeCharts.t);
  drawHomeCharts.t = setTimeout(drawHomeCharts, 150);
});
function modelOf(j) {
  return String((j.serve && j.serve.model) || jobLabel(j))
    .split("/")
    .filter(Boolean)
    .pop();
}
