/* ---- Monitoring: speed, load and failures of the shared models (api/monitor). The gateway's records hold no question and no answer. ---- */
var MO = null,
  MOF = { period: "day", model: "", user: "", by: "people", only: "" },
  MOSEQ = 0;
var MO_KIND = {
  ok: ["running", "Answered"],
  left: ["cancelled", "Closed by the caller"],
  limited: ["queued", "Over a limit"],
  refused: ["cancelled", "Not valid"],
  failed: ["failed", "Failed"],
};
function moShown() {
  return routeName() === "monitoring";
}
function moLoad() {
  var n = ++MOSEQ;
  return api(
    "api/monitor?period=" +
      MOF.period +
      "&model=" +
      encodeURIComponent(MOF.model) +
      "&user=" +
      encodeURIComponent(MOF.user),
    { cache: "no-store" },
  )
    .then(function (r) {
      if (n !== MOSEQ) return; /* an older answer must not replace the one just asked for */
      if (r.ok) {
        MO = r.j;
        renderMonitoring();
      } else setHtml($("#mo-warn"), moNote("bad", esc(r.j.error || "The numbers could not be read."), ""));
    })
    .catch(function () {});
}
setInterval(function () {
  if (moShown() && !document.hidden) moLoad();
}, 8000);
window.addEventListener("xroute", function () {
  if (moShown()) moLoad();
});
function moSecs(v) {
  if (v == null) return "–";
  if (v < 9.95) return Number(v).toFixed(v < 0.995 ? 2 : 1) + " s";
  if (v < 119.5) return Math.round(v) + " s";
  return Math.floor(v / 60) + " min" + (Math.round(v % 60) ? " " + Math.round(v % 60) + " s" : "");
}
function moMs(v) {
  return v == null ? "–" : v < 1 ? Math.round(v * 1000) + " ms" : moSecs(v);
}
function moMsAxis(v) {
  return v < 1 ? Math.round(v * 1000) + " ms" : +v.toFixed(2) + " s";
}
function moShare(part, all) {
  var p = all ? (100 * part) / all : 0;
  return (p && p < 0.1 ? "<0.1" : p.toFixed(p && p < 10 ? 1 : 0)) + "%";
}
function moWhen(t, width) {
  var d = new Date(t * 1000),
    hm = function (x) {
      return ("0" + x.getHours()).slice(-2) + ":" + ("0" + x.getMinutes()).slice(-2);
    };
  if (width >= 86400) return vDay(d);
  return (width > 3600 ? vDay(d) + ", " : "") + hm(d) + "–" + hm(new Date((t + width) * 1000));
}
function moTick(t) {
  var d = new Date(t * 1000);
  return MO.width > 3600 ? vDay(d) : ("0" + d.getHours()).slice(-2) + ":" + ("0" + d.getMinutes()).slice(-2);
}
function moTop(m) {
  if (m >= 4) return vNice(m);
  var steps = [0.1, 0.2, 0.5, 1, 2, 4];
  return steps.filter(function (s) {
    return s >= m;
  })[0];
}
function moNote(level, text, button) {
  return '<div class="acwarn' + (level === "bad" ? " bad" : "") + '"><span>' + text + "</span>" + button + "</div>";
}
/* One chart: stacked bars, or lines with a gap where nothing was measured. */
function moChart(id, o) {
  var el = $("#" + id);
  if (!el || !el.clientWidth) return;
  var bars = MO.bars,
    n = bars.length,
    vals = bars.map(function (b) {
      return o.series.map(function (s) {
        return s.v(b);
      });
    }),
    any = vals.some(function (v) {
      return v.some(function (x) {
        return x;
      });
    });
  if (!any) {
    el.innerHTML = '<div class="empty">' + (MO.total.requests ? o.none : "No requests in this period.") + "</div>";
    el.onmousemove = el.onmouseleave = null;
    vTip(el.closest(".vcard"), null);
    return;
  }
  var W = el.clientWidth - 48,
    H = vH(el),
    L = 48,
    B = 22,
    T = 8,
    pw = W - L,
    ph = H - B - T,
    band = pw / n,
    bw = Math.max(2, Math.min(16, band - 2)),
    max = moTop(
      Math.max.apply(
        null,
        vals.map(function (v) {
          return o.lines
            ? Math.max.apply(null, v)
            : v.reduce(function (a, x) {
                return a + x;
              }, 0);
        }),
      ),
    ),
    y = function (v) {
      return T + ph - (ph * v) / max;
    },
    x = function (i) {
      return L + band * i + band / 2;
    };
  var grid = [0, max / 2, max]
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
        o.axis(v) +
        "</text>"
      );
    })
    .join("");
  var lines = o.lines
    ? o.series
        .map(function (s, k) {
          var d = "",
            on = false;
          vals.forEach(function (v, i) {
            if (v[k] == null) on = false;
            else {
              d += (on ? "L" : "M") + x(i).toFixed(1) + "," + y(v[k]).toFixed(1);
              on = true;
            }
          });
          return '<path class="mline ' + s.c + '" d="' + d + '"/>';
        })
        .join("")
    : "";
  var marks = bars
    .map(function (b, i) {
      var h = "",
        base = 0,
        last = -1;
      vals[i].forEach(function (v, k) {
        if (v) last = k;
      });
      o.series.forEach(function (s, k) {
        var v = vals[i][k];
        if (o.lines) {
          if (v != null)
            h += '<circle class="mdot ' + s.c + '" cx="' + x(i) + '" cy="' + y(v) + '" r="' + (n > 40 ? 2 : 3) + '"/>';
        } else if (v) {
          var top = y(base + v),
            full = (ph * v) / max,
            hh = Math.max(1.5, full - (base && full > 5 ? 2 : 0));
          h +=
            k === last
              ? '<path class="bar ' + s.c + '" d="' + vBarPath(x(i) - bw / 2, top, bw, hh) + '"/>'
              : '<path class="bar ' +
                s.c +
                '" d="M' +
                (x(i) - bw / 2) +
                "," +
                top +
                "h" +
                bw +
                "v" +
                hh +
                "h-" +
                bw +
                'z"/>';
          base += v;
        }
      });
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
        (o.lines
          ? '<line class="mcross" x1="' + x(i) + '" x2="' + x(i) + '" y1="' + T + '" y2="' + (T + ph) + '"/>'
          : "") +
        h +
        "</g>"
      );
    })
    .join("");
  var step = n === 28 ? 4 : Math.ceil(n / 6) /* seven days: one label a day */,
    ticks = bars
      .map(function (b, i) {
        return (n - 1 - i) % step === 0 && i
          ? '<text class="axis" x="' +
              Math.min(x(i), W - 18) +
              '" y="' +
              (H - 4) +
              '" text-anchor="middle">' +
              moTick(b.t) +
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
    '" role="img" aria-label="' +
    esc(o.label) +
    '">' +
    grid +
    lines +
    marks +
    ticks +
    '</svg><table class="vh"><caption>' +
    esc(o.label) +
    "</caption><tr><th>Time</th>" +
    o.series
      .map(function (s) {
        return "<th>" + s.n + "</th>";
      })
      .join("") +
    "</tr>" +
    bars
      .map(function (b, i) {
        return b.requests
          ? "<tr><td>" +
              moWhen(b.t, MO.width) +
              "</td>" +
              vals[i]
                .map(function (v) {
                  return "<td>" + o.show(v) + "</td>";
                })
                .join("") +
              "</tr>"
          : "";
      })
      .join("") +
    "</table>";
  var off = function () {
    el.querySelectorAll("g.on").forEach(function (g) {
      g.classList.remove("on");
    });
  };
  el.onmousemove = function (e) {
    var g = e.target.closest && e.target.closest("g[data-i]"),
      card = el.closest(".vcard");
    off();
    if (!g) return vTip(card, null);
    g.classList.add("on");
    var i = +g.getAttribute("data-i"),
      b = bars[i],
      rc = card.getBoundingClientRect(),
      br = g.querySelector(".hit").getBoundingClientRect();
    vTip(
      card,
      "<b>" +
        moWhen(b.t, MO.width) +
        "</b>" +
        (b.requests
          ? o.series
              .map(function (s, k) {
                return '<br><i class="mkey ' + s.c + '"></i>' + s.n + ": " + o.show(vals[i][k]);
              })
              .join("") + (o.more ? o.more(b) : "")
          : "<br><span>No requests</span>"),
      br.left - rc.left + br.width / 2,
      br.top - rc.top + 60,
    );
  };
  el.onmouseleave = function () {
    off();
    vTip(el.closest(".vcard"), null);
  };
}
function drawMonitoring() {
  if (!MO || !MO.used) return;
  var num = function (v) {
      return big(v || 0);
    },
    axisS = function (v) {
      return v >= 120 ? Math.round(v / 60) + " min" : +v.toFixed(2) + " s";
    };
  moChart("mo-c-req", {
    label: "Requests over time",
    axis: function (v) {
      return v % 1 ? "" : big(v);
    },
    show: num,
    series: [
      {
        n: "Answered",
        c: "a",
        v: function (b) {
          return b.ok + b.left;
        },
      },
      {
        n: "Turned away",
        c: "w",
        v: function (b) {
          return b.limited + b.refused;
        },
      },
      {
        n: "Failed",
        c: "f",
        v: function (b) {
          return b.failed;
        },
      },
    ],
  });
  moChart("mo-c-tok", {
    label: "Tokens over time",
    none: "No tokens in this period.",
    axis: big,
    show: num,
    series: [
      {
        n: "Answers",
        c: "a",
        v: function (b) {
          return b.out;
        },
      },
      {
        n: "Questions",
        c: "g",
        v: function (b) {
          return b.in;
        },
      },
    ],
  });
  moChart("mo-c-users", {
    label: "People asking",
    none: "Nobody asked in this period.",
    axis: function (v) {
      return v % 1 ? "" : big(v);
    },
    show: num,
    series: [
      {
        n: "People",
        c: "a",
        v: function (b) {
          return b.users;
        },
      },
    ],
  });
  [
    ["mo-c-first", "Time to the first word", "first", "Not measured in this period."],
    ["mo-c-total", "Time for the whole answer", "total", "No answers in this period."],
    ["mo-c-tpot", "Time per token", "tpot", "No answers of more than one token in this period."],
  ].forEach(function (c) {
    moChart(c[0], {
      label: c[1],
      none: c[3],
      lines: true,
      axis: c[2] === "tpot" ? moMsAxis : axisS,
      show: c[2] === "tpot" ? moMs : moSecs,
      series: [
        {
          n: "Slowest 5%",
          c: "g",
          v: function (b) {
            return b[c[2] + "_slow"];
          },
        },
        {
          n: "Typical",
          c: "a",
          v: function (b) {
            return b[c[2] + "_typical"];
          },
        },
      ],
    });
  });
}
function moPick(sel, names, all, value) {
  if (value && names.indexOf(value) < 0) names = names.concat(value);
  setHtml(
    sel,
    '<option value="">' +
      all +
      "</option>" +
      names
        .map(function (n) {
          return "<option>" + esc(n) + "</option>";
        })
        .join(""),
  );
  sel.value = value;
}
function renderMonitoring() {
  if (!MO || !moShown()) return;
  var t = MO.total;
  $("#mo-none").hidden = MO.used;
  $("#mo-main").hidden = $("#mo-filters").hidden = !MO.used;
  setHtml(
    $("#mo-warn"),
    MO.warnings
      .map(function (w) {
        return moNote(
          w.level,
          esc(w.text),
          w.job && /^\d+$/.test(w.job)
            ? '<button type="button" class="btn small" data-mojob="' + esc(w.job) + '">Open the job</button>'
            : w.person
              ? '<button type="button" class="btn small" data-moperson="' + esc(w.person) + '">Open details</button>'
              : w.go
                ? '<button type="button" class="btn small" data-go="' + esc(w.go) + '">Open API access</button>'
                : "",
        );
      })
      .join(""),
  );
  if (!MO.used) return;
  moPick($("#mo-model"), MO.names.models, "All models", MOF.model);
  moPick($("#mo-user"), MO.names.people, "All people", MOF.user);
  var turned = t.limited + t.refused;
  $("#mo-k-r").textContent = big(t.requests);
  $("#mo-k-r-s").textContent = turned ? big(turned) + " turned away" : t.requests ? "None turned away" : "";
  $("#mo-k-f").textContent = t.requests ? moShare(t.failed, t.requests) : "0";
  $("#mo-k-f-s").textContent = t.requests ? big(t.failed) + " of " + big(t.requests) : "";
  [
    ["w", "first"],
    ["a", "total"],
  ].forEach(function (k) {
    $("#mo-k-" + k[0]).textContent = moSecs(t[k[1] + "_typical"]);
    $("#mo-k-" + k[0] + "-s").textContent =
      t[k[1] + "_slow"] == null ? "" : "Slowest 5%: " + moSecs(t[k[1] + "_slow"]) + " or more";
  });
  $("#mo-k-p").textContent = moMs(t.tpot_typical);
  $("#mo-k-p-s").textContent = t.tpot_slow == null ? "" : "Slowest 5%: " + moMs(t.tpot_slow) + " or more";
  $("#mo-k-t").textContent = big(t.in + t.out);
  $("#mo-k-t-s").textContent = big(t.in) + " question, " + big(t.out) + " answer";
  drawMonitoring();
  setHtml(
    $("#mo-srv"),
    MO.servers.length
      ? MO.servers
          .map(function (s) {
            var full = s.cache != null && s.cache >= 0.95;
            return (
              "<tr" +
              (/^\d+$/.test(s.job) ? ' data-mojob="' + esc(s.job) + '"' : "") +
              '><td><b style="font-weight:500">' +
              esc(s.share) +
              '</b><span class="sb">' +
              esc(s.model || "") +
              "</span></td><td>" +
              (s.up === true
                ? acSt("running", "Ready")
                : s.up === false
                  ? acSt("failed", "Not answering")
                  : acSt("queued", "Not checked")) +
              '</td><td class="num">' +
              (s.running == null ? s.active : s.running) +
              '</td><td class="num">' +
              (s.waiting == null ? "–" : s.waiting) +
              '</td><td class="num">' +
              (s.cache == null
                ? "–"
                : '<span class="mbar' +
                  (full ? " full" : "") +
                  '"><i style="width:' +
                  Math.round(100 * s.cache) +
                  '%"></i></span>' +
                  moShare(s.cache, 1)) +
              '</td><td class="muted">' +
              (s.ends ? acEnds(s.ends) : "–") +
              "</td>" +
              (/^\d+$/.test(s.job) ? jidCell(s.job) : '<td class="muted">' + esc(s.node) + "</td>") +
              "</tr>"
            );
          })
          .join("")
      : '<tr class="nohit"><td colspan="7" class="xempty"><b>No chat server is running</b>Share a model under API access to start one.</td></tr>',
  );
  document.querySelectorAll("#mo-by button").forEach(function (b) {
    var on = b.getAttribute("data-moby") === MOF.by;
    b.classList.toggle("on", on);
    b.setAttribute("aria-selected", on);
  });
  setHtml($("#mo-byh"), MOF.by === "people" ? "Person" : "Model");
  setHtml(
    $("#mo-byrows"),
    MO[MOF.by].length
      ? pageOf("mb", MO[MOF.by])
          .map(function (x) {
            return (
              "<tr><td>" +
              esc(x.name) +
              '</td><td class="num">' +
              big(x.requests) +
              '</td><td class="num">' +
              big(x.in + x.out) +
              '</td><td class="num">' +
              moSecs(x.first_typical) +
              '</td><td class="num">' +
              big(x.failed) +
              "</td></tr>"
            );
          })
          .join("")
      : (setHtml($("#pg-mb"), ""),
        '<tr class="nohit"><td colspan="5" class="moempty">No requests in this period.</td></tr>'),
  );
  setHtml(
    $("#mo-why"),
    MO.reasons.length
      ? MO.reasons
          .map(function (r) {
            return "<tr><td>" + esc(r.why) + '</td><td class="num">' + big(r.n) + "</td></tr>";
          })
          .join("")
      : '<tr class="nohit"><td colspan="2" class="moempty">' +
          (t.requests ? "Every request was answered." : "No requests in this period.") +
          "</td></tr>",
  );
  moRequests();
}
function moRequests() {
  var list = MO.requests.filter(function (r) {
    return !MOF.only || (r.outcome !== "ok" && r.outcome !== "left");
  });
  document.querySelectorAll("#mo-only button").forEach(function (b) {
    var on = b.getAttribute("data-moonly") === MOF.only;
    b.classList.toggle("on", on);
    b.setAttribute("aria-selected", on);
  });
  setHtml(
    $("#mo-req"),
    list.length
      ? pageOf("mr", list)
          .map(function (r) {
            var k = MO_KIND[r.outcome];
            return (
              '<tr title="' +
              esc(r.request ? "Request " + r.request : "") +
              '"><td class="muted" title="' +
              esc(new Date(r.t * 1000).toLocaleString()) +
              '">' +
              ago(r.t) +
              "</td><td>" +
              esc(r.user) +
              "</td><td>" +
              esc(r.model) +
              "</td><td>" +
              acSt(k[0], k[1]) +
              (r.why || r.n > 1
                ? '<span class="sb">' +
                  esc([r.why, r.n > 1 ? r.n + " times" : ""].filter(Boolean).join(" · ")) +
                  "</span>"
                : "") +
              '</td><td class="num">' +
              big(r.in) +
              '</td><td class="num">' +
              big(r.out) +
              '</td><td class="num">' +
              moSecs(r.first) +
              '</td><td class="num">' +
              moSecs(r.s) +
              "</td></tr>"
            );
          })
          .join("")
      : (setHtml($("#pg-mr"), ""),
        '<tr class="nohit"><td colspan="8" class="xempty"><b>' +
          (MOF.only ? "Every request was answered" : "No requests") +
          "</b>" +
          (MOF.only ? "Nothing was turned away and nothing failed." : "Nobody asked a shared model in this period.") +
          "</td></tr>"),
  );
}
PG_DRAW.mb = PG_DRAW.mr = function () {
  renderMonitoring();
};
document.addEventListener("change", function (e) {
  var k = { "mo-period": "period", "mo-model": "model", "mo-user": "user" }[e.target.id];
  if (!k) return;
  MOF[k] = e.target.value;
  PG.mr = PG.mb = 0;
  moLoad();
});
document.addEventListener("click", function (e) {
  var t = e.target.closest ? e.target : null,
    b;
  if (!t || !moShown()) return;
  if ((b = t.closest("[data-moby]"))) {
    MOF.by = b.getAttribute("data-moby");
    PG.mb = 0;
    renderMonitoring();
  } else if ((b = t.closest("[data-moonly]"))) {
    MOF.only = b.getAttribute("data-moonly");
    PG.mr = 0;
    renderMonitoring();
  } else if ((b = t.closest("[data-moperson]"))) {
    var n = b.getAttribute("data-moperson");
    go("access");
    acLoad().then(function () {
      personDetails(n);
    });
  } else if ((b = t.closest("[data-mojob]")) && !t.closest("[data-jcp]")) {
    go("home");
    jselect(Number(b.getAttribute("data-mojob")));
  }
});
window.addEventListener("resize", function () {
  clearTimeout(drawMonitoring.t);
  drawMonitoring.t = setTimeout(function () {
    if (moShown()) drawMonitoring();
  }, 150);
});
if (moShown()) moLoad();
