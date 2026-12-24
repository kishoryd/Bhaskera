/* ---- pages of 25 rows under the Datasets, Models and Training tables, like the Jobs list ---- */
var PG = {},
  PGS = 25,
  PG_SIZES = [5, 10, 25, 50, 100],
  PG_DEF = { hr: 5, ha: 5 },
  PG_FIX = { ev: 10, ej: 5, dep: 5, ready: 10, ap: 10, ag: 5, mb: 5, mr: 10 };
var PG_AUTO = {}; /* rows that fit the screen, per list, until the user picks a size */
function pgChosen(k) {
  var n = 0;
  try {
    n = +localStorage.getItem("exa-pgs2-" + k) || 0;
  } catch (e) {}
  return PG_SIZES.indexOf(n) >= 0 ? n : 0;
}
function pgSize(k) {
  return PG_DEF[k] || pgChosen(k) || PG_FIX[k] || PG_AUTO[k] || PGS;
} /* Home cards: always 5, no picker */
function pgFit() {
  clearTimeout(pgFit.t);
  pgFit.t = setTimeout(pgFitNow, 40);
}
function pgFitNow() {
  var c = $("#content"),
    inner = c && c.querySelector(".inner");
  if (!inner || !c.clientHeight) return;
  if ((pgFitNow.n = (pgFitNow.n || 0) + 1) > 6) return; /* never loop: a few passes settle it */
  clearTimeout(pgFitNow.r);
  pgFitNow.r = setTimeout(function () {
    pgFitNow.n = 0;
  }, 800);
  var free = c.clientHeight - inner.offsetHeight,
    MIN = 3,
    todo = [];
  Object.keys(PG_DRAW)
    .concat("j")
    .forEach(function (k) {
      if (PG_DEF[k] || PG_FIX[k] || pgChosen(k)) return;
      var el = k === "j" ? $("#pgz") : document.getElementById("pg-" + k);
      if (!el) return;
      var box = k === "j" ? $("#rows") : el.parentNode;
      if (!box || !box.offsetParent) return;
      var tb = k === "j" ? $("#rows") : box.querySelector("tbody");
      if (!tb) return;
      var rows = tb.querySelectorAll("tr[data-id],tr[data-side],tr:not(:only-child)"),
        cur = rows.length;
      if (!cur) return;
      var h = rows[0].getBoundingClientRect().height;
      if (!h) return;
      todo.push({ k: k, cur: cur, h: h });
    });
  todo.sort(function (a, b) {
    return b.cur - a.cur;
  });
  todo.forEach(function (t) {
    var n = t.cur,
      z = pgSize(t.k);
    if (free < 0) {
      n = Math.max(MIN, t.cur - Math.ceil(-free / t.h));
      free += (t.cur - n) * t.h;
    } else if (free >= t.h && t.cur === z) {
      var add = Math.floor(free / t.h);
      n = Math.min(100, t.cur + add);
      free -= add * t.h;
    }
    if (n !== z) {
      PG_AUTO[t.k] = n;
      if (t.k === "j") drawJobs(false);
      else PG_DRAW[t.k]();
    }
  });
}
window.addEventListener("resize", function () {
  pgFitNow.n = 0;
  pgFit();
});
if (window.ResizeObserver)
  window.addEventListener("DOMContentLoaded", function () {
    var i = document.querySelector("#content .inner");
    if (i)
      new ResizeObserver(function () {
        pgFit();
      }).observe(i);
  }); /* a banner sliding in changes the room left: count again */
window.addEventListener("xroute", function () {
  pgFitNow.n = 0;
  setTimeout(pgFit, 60);
});
function pgSel(k) {
  var z = pgSize(k);
  return (
    '<label class="pgz">' +
    (PG_DEF[k] ? '<span class="vh">Items per page</span>' : "Items per page") +
    '<select data-pgs="' +
    k +
    '" aria-label="Items per page">' +
    (PG_SIZES.indexOf(z) < 0
      ? PG_SIZES.concat(z).sort(function (a, b) {
          return a - b;
        })
      : PG_SIZES
    )
      .map(function (n) {
        return "<option" + (n === z ? " selected" : "") + ">" + n + "</option>";
      })
      .join("") +
    "</select></label>"
  );
}
document.addEventListener("change", function (e) {
  var k = e.target.getAttribute && e.target.getAttribute("data-pgs");
  if (!k) return;
  try {
    localStorage.setItem("exa-pgs2-" + k, e.target.value);
  } catch (x) {}
  if (k === "j") {
    JS.page = 0;
    drawJobs(true);
  } else {
    PG[k] = 0;
    PG_DRAW[k]();
  }
});
var PG_DRAW = {
  ap: function () {
    renderAccess();
  },
  ag: function () {
    renderAccess();
  },
  ej: function () {
    renderEvJobs();
  },
  dep: function () {
    renderDeploy();
  },
  ready: function () {
    renderDeploy();
  },
  hr: function () {
    renderMenus();
  },
  ha: function () {
    renderMenus();
  },
  d: function () {
    renderData();
  },
  mt: function () {
    renderModels();
  },
  mf: function () {
    renderModels();
  },
  r: function () {
    renderRuns();
  },
  ev: function () {
    renderCompare();
  },
};
/* ---- the same pieces on every list: sortable headers, row icons with a menu, the Job ID cell ---- */
var SORTS = {},
  SORTF = {
    ap: {
      name: function (p) {
        return p.name.toLowerCase();
      },
      n: function (p) {
        return p.today.requests || 0;
      },
      size: function (p) {
        return p.today.tokens || 0;
      },
    },
    r: {
      status: function (x) {
        return x.status;
      },
      name: function (x) {
        return String(x.name || "").toLowerCase();
      },
      started: function (x) {
        return x.started;
      },
      secs: function (x) {
        return x.duration_s;
      },
      loss: function (x) {
        return x.eval_loss;
      },
      kwh: function (x) {
        return x.energy_kwh;
      },
    },
    ev: {
      name: function (x) {
        return String(x.name || "").toLowerCase();
      },
      n: function (x) {
        return evStats(x).n;
      },
      avg: function (x) {
        return evStats(x).avg;
      },
      started: function (x) {
        return x.started;
      },
    },
    ej: {
      st: function (x) {
        return x.st;
      },
      name: function (x) {
        return String(x.name || "").toLowerCase();
      },
      kind: function (x) {
        return x.kind;
      },
      id: function (x) {
        return Number(x.id);
      },
    },
    dep: {
      st: function (x) {
        return x.st;
      },
      name: function (x) {
        var sv = (x.j && x.j.serve) || {};
        return String(sv.model || (x.run && x.run.name) || x.name || "")
          .split("/")
          .pop()
          .toLowerCase();
      },
      secs: function (x) {
        return x.secs;
      },
      id: function (x) {
        return x.id;
      },
    },
    ready: {
      name: function (x) {
        return String(x.name || "").toLowerCase();
      },
      t: function (x) {
        return x.t;
      },
    },
    mt: {
      name: function (x) {
        return String(x.name || "").toLowerCase();
      },
      type: function (x) {
        return x.type;
      },
      size: function (x) {
        return x.size;
      },
      t: function (x) {
        return x.t;
      },
      loss: function (x) {
        return x.loss;
      },
    },
    d: {
      name: function (x) {
        return String((x.d && x.d.name) || "").toLowerCase();
      },
    },
  };
function sortList(k, list) {
  var s = SORTS[k],
    f = s && SORTF[k] && SORTF[k][s.col];
  if (!f) return list;
  return list
    .map(function (x, i) {
      return [x, i];
    })
    .sort(function (a, b) {
      var va = f(a[0]),
        vb = f(b[0]),
        na = va == null || va === "" || (typeof va === "number" && isNaN(va)),
        nb = vb == null || vb === "" || (typeof vb === "number" && isNaN(vb));
      if (na || nb) return na && nb ? a[1] - b[1] : na ? 1 : -1;
      var c = va < vb ? -1 : va > vb ? 1 : 0;
      return c ? c * s.dir : a[1] - b[1];
    })
    .map(function (p) {
      return p[0];
    });
}
function sth(k, col, label, cls, title) {
  var s = SORTS[k],
    on = s && s.col === col,
    ar = '<svg class="ic sa"><use href="#i-sort"/></svg>',
    num = /num/.test(cls || "");
  return (
    '<th class="sortable' +
    (cls ? " " + cls : "") +
    '" data-sk="' +
    k +
    ":" +
    col +
    '"' +
    (on ? ' aria-sort="' + (s.dir > 0 ? "ascending" : "descending") + '"' : "") +
    (title ? ' title="' + esc(title) + '"' : "") +
    ">" +
    (num ? ar + label : label + ar) +
    "</th>"
  );
}
function markSorts() {
  document.querySelectorAll("th[data-sk]").forEach(function (th) {
    var a = th.getAttribute("data-sk").split(":"),
      s = SORTS[a[0]];
    if (s && s.col === a[1]) th.setAttribute("aria-sort", s.dir > 0 ? "ascending" : "descending");
    else th.removeAttribute("aria-sort");
  });
}
document.addEventListener("click", function (e) {
  var th = e.target.closest && e.target.closest("th[data-sk]");
  if (!th) return;
  var a = th.getAttribute("data-sk").split(":"),
    s = SORTS[a[0]];
  var num = /^(started|t|secs|size|loss|kwh|n|avg|id)$/.test(a[1]);
  SORTS[a[0]] = s && s.col === a[1] ? { col: a[1], dir: -s.dir } : { col: a[1], dir: num ? -1 : 1 };
  PG[a[0]] = 0;
  (PG_DRAW[a[0]] || function () {})();
  markSorts();
});
function riaBtn(icon, label, attrs, cls) {
  return (
    '<button type="button" class="ria' +
    (cls ? " " + cls : "") +
    '" ' +
    attrs +
    ' aria-label="' +
    esc(label) +
    '" title="' +
    esc(label) +
    '">' +
    ic(icon) +
    "</button>"
  );
}
function rowActs(icons, key, more) {
  return '<div class="runact">' + icons.join("") + (more && more.length ? rowMenu(key, more) : "") + "</div>";
}
function jidCell(id) {
  return (
    '<td class="jidc">' +
    esc(id) +
    '<button type="button" class="jdel jcp" data-jcp="' +
    esc(id) +
    '" aria-label="Copy job ID ' +
    esc(id) +
    '" title="Copy job ID">' +
    ic("copy") +
    "</button></td>"
  );
}
document.addEventListener(
  "click",
  function (e) {
    var t = e.target;
    if (!t.closest) return;
    var b;
    if ((b = t.closest("[data-jcp]")) && !b.closest("#rows")) {
      e.stopPropagation();
      var jid = b.getAttribute("data-jcp");
      (navigator.clipboard ? navigator.clipboard.writeText(jid) : Promise.reject())
        .then(function () {
          copiedTick(b, "Job ID copied");
        })
        .catch(function () {
          window.prompt("Copy this:", jid);
        });
      return;
    }
    if ((b = t.closest("[data-ropen]"))) {
      var tr = b.closest("tr[data-side]");
      if (tr) sideOpenKey(tr.getAttribute("data-side"));
      return;
    }
    if ((b = t.closest("[data-dep-path]")) && !b.closest("#readyrows")) {
      e.stopPropagation();
      launchForm.hours = "";
      launchForm.pick = "m:" + b.getAttribute("data-dep-path");
      launchForm.run = null;
      openStart("serve");
      return;
    }
    if ((b = t.closest("[data-open=serve]")) && !b.closest("#readyrows")) {
      e.stopPropagation();
      launchForm.hours = "";
      openStart("serve", b.getAttribute("data-run"));
      return;
    }
  },
  true,
);
function pageOf(k, list) {
  list = sortList(k, list);
  setTimeout(markSorts, 0);
  var z = pgSize(k),
    pages = Math.max(1, Math.ceil(list.length / z));
  if ((PG[k] || 0) >= pages) PG[k] = pages - 1;
  var p = PG[k] || 0,
    from = p * z,
    part = list.slice(from, from + z);
  var el = document.getElementById("pg-" + k);
  if (el && PG_DEF[k])
    el.innerHTML = list.length
      ? '<div class="pg pgs"><span class="grow">' +
        (from + 1) +
        "–" +
        (from + part.length) +
        " of " +
        list.length +
        "</span>" +
        '<button type="button" data-pg="' +
        k +
        ':-1"' +
        (p === 0 ? " disabled" : "") +
        ' aria-label="Previous page"><svg class="ic"><use href="#i-chevl"/></svg></button><button type="button" data-pg="' +
        k +
        ':1"' +
        (p >= pages - 1 ? " disabled" : "") +
        ' aria-label="Next page"><svg class="ic"><use href="#i-chevr"/></svg></button></div>'
      : ""; /* Home cards: a compact pager */
  else if (el)
    el.innerHTML =
      list.length && pages > 1
        ? '<div class="pg">' +
          pgSel(k) +
          '<span class="grow">' +
          (from + 1) +
          "–" +
          (from + part.length) +
          " of " +
          list.length +
          (list.length === 1 ? " item" : " items") +
          "</span><span>" +
          (p + 1) +
          " of " +
          pages +
          (pages === 1 ? " page" : " pages") +
          "</span>" +
          '<button type="button" data-pg="' +
          k +
          ':-1"' +
          (p === 0 ? " disabled" : "") +
          ' aria-label="Previous page"><svg class="ic"><use href="#i-chevl"/></svg></button><button type="button" data-pg="' +
          k +
          ':1"' +
          (p >= pages - 1 ? " disabled" : "") +
          ' aria-label="Next page"><svg class="ic"><use href="#i-chevr"/></svg></button></div>'
        : "";
  if (!PG_DEF[k]) pgFit();
  return part;
}
document.addEventListener("click", function (e) {
  var b = e.target.closest && e.target.closest("[data-pg]");
  if (!b || b.disabled) return;
  var a = b.getAttribute("data-pg").split(":");
  PG[a[0]] = Math.max(0, (PG[a[0]] || 0) + Number(a[1]));
  PG_DRAW[a[0]]();
});
