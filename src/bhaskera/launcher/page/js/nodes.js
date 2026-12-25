/* key numbers, the failed-job note, the node map */
function drawKpis(rows) {
  var s = state || {},
    run = rows.filter(function (r) {
      return r.st === "running" || r.st === "serving";
    }),
    q = rows.filter(function (r) {
      return r.st === "queued";
    }),
    f = rows.filter(function (r) {
      return r.st === "failed" && !r.fixed && (!r.end || Date.now() - r.end < 864e5);
    }); /* the list keeps weeks of jobs; this tile counts the last day */
  var nodes = run.reduce(function (a, r) {
    return a + r.nodes;
  }, 0);
  $("#k-run").textContent = run.length;
  $("#k-run-s").textContent = run.length
    ? "Using " + nodes + (nodes === 1 ? " node" : " nodes") + (GPN ? ", " + nodes * GPN + " GPUs" : "")
    : "Nothing running";
  var soon = q
    .map(function (r) {
      return r.j.start_est ? Date.parse(r.j.start_est) : NaN;
    })
    .filter(function (t) {
      return !isNaN(t);
    })
    .sort()[0];
  $("#k-q").textContent = q.length;
  $("#k-q-s").textContent = !q.length
    ? "Nothing waiting"
    : soon
      ? "Next start about " + when(soon)
      : "Start time not known yet";
  $("#k-f").textContent = f.length;
  $("#k-f-s").innerHTML = f.length ? '<a href="#" data-tab="failed">Show failed jobs</a>' : "None";
  var c = s.credits,
    T = s.totals || {},
    big = function (v) {
      return Math.round(+v || 0).toLocaleString("en-US");
    };
  if (c && !c.error && c.used != null) {
    $("#k-a-l").textContent = c.unit ? c.unit.charAt(0).toUpperCase() + c.unit.slice(1) : "Allocation";
    $("#k-a-l").title = "Account " + c.account;
    if (c.total) {
      var pc = Math.min(100, (100 * c.used) / c.total);
      $("#k-a").innerHTML = big(c.used) + " <small>of " + big(c.total) + "</small>";
      $("#k-a-m").hidden = false;
      $("#k-a-m").setAttribute("aria-valuenow", Math.round(pc));
      $("#k-a-m").setAttribute("aria-label", Math.round(pc) + " percent of the allocation used");
      $("#k-a-m").firstChild.style.width = pc.toFixed(1) + "%";
      $("#k-a-s").textContent = big(c.free) + " " + (c.unit || "") + " left";
    } else {
      $("#k-a").innerHTML = big(c.used) + " <small>used</small>";
      $("#k-a-m").hidden = true;
      $("#k-a-s").textContent = "No limit set";
    }
  } else {
    $("#k-a-l").textContent = "GPUs in use";
    $("#k-a").innerHTML = (T.gpus || 0) + " <small>GPUs</small>";
    $("#k-a-m").hidden = true;
    $("#k-a-s").textContent =
      T.gpu_util != null ? "Busy " + T.gpu_util + "% on average" : "Allocation not reported by this cluster";
  }
  JS.failed = f
    .slice()
    .sort(function (a, b) {
      return b.id - a.id;
    })
    .filter(function (r) {
      return bellCleared().indexOf(r.id) < 0;
    });
  var unread = JS.failed.filter(function (r) {
    return r.id > bellSeen();
  }).length;
  $("#bell-n").hidden = !unread;
  $("#bellbtn").setAttribute(
    "aria-label",
    unread ? unread + " new failed job" + (unread > 1 ? "s" : "") : "Notifications",
  );
}
/* Notifications you clear stay cleared in this browser; the jobs themselves stay in the Jobs list. */
function bellCleared() {
  try {
    return JSON.parse(localStorage.getItem("exaai-bell-cleared") || "[]");
  } catch (e) {
    return [];
  }
}
function bellClear(ids) {
  var c = bellCleared();
  ids.forEach(function (i) {
    if (c.indexOf(i) < 0) c.push(i);
  });
  try {
    localStorage.setItem("exaai-bell-cleared", JSON.stringify(c.slice(-300)));
  } catch (e) {}
  JS.failed = (JS.failed || []).filter(function (r) {
    return ids.indexOf(r.id) < 0;
  });
  var p = $("#pop");
  if (popFor && popFor.id === "bellbtn") p.innerHTML = bellMenu();
}
function bellGone(el, dir) {
  var id = Number(el.getAttribute("data-bid"));
  el.style.transition = "transform .2s ease,opacity .2s ease";
  el.style.transform = "translateX(" + (dir < 0 ? -110 : 110) + "%)";
  el.style.opacity = "0";
  setTimeout(function () {
    el.style.transition = "height .18s ease";
    el.style.height = el.offsetHeight + "px";
    void el.offsetHeight;
    el.style.height = "0";
    setTimeout(function () {
      bellClear([id]);
    }, 180);
  }, 200);
}
document.addEventListener(
  "click",
  function (e) {
    var b = e.target.closest && e.target.closest("#pop [data-bclear]");
    if (!b) return;
    e.stopImmediatePropagation();
    e.preventDefault();
    var v = b.getAttribute("data-bclear");
    if (v === "all")
      bellClear(
        (JS.failed || []).map(function (r) {
          return r.id;
        }),
      );
    else bellGone(b.closest(".bnote"), -1);
  },
  true,
);
(function () {
  var sw = null; /* swipe a notification sideways to clear it */
  document.addEventListener(
    "pointerdown",
    function (e) {
      var n = e.target.closest && e.target.closest("#pop .bnote");
      if (!n || e.target.closest("[data-bclear]")) return;
      sw = { n: n, x: e.clientX, dx: 0 };
      window.BELL_SWIPE = true;
    },
    true,
  );
  document.addEventListener(
    "pointermove",
    function (e) {
      if (!sw) return;
      sw.dx = e.clientX - sw.x;
      if (Math.abs(sw.dx) > 6) {
        sw.n.classList.add("swiping");
        sw.n.style.transform = "translateX(" + sw.dx + "px)";
        sw.n.style.opacity = String(Math.max(0.2, 1 - Math.abs(sw.dx) / 260));
      }
    },
    true,
  );
  document.addEventListener(
    "pointerup",
    function () {
      if (!sw) return;
      var s = sw;
      sw = null;
      setTimeout(function () {
        window.BELL_SWIPE = false;
      }, 400);
      if (Math.abs(s.dx) > 90) {
        s.n._swiped = true;
        bellGone(s.n, s.dx);
      } else {
        s.n.style.transition = "transform .15s ease,opacity .15s ease";
        s.n.style.transform = "";
        s.n.style.opacity = "";
        setTimeout(function () {
          s.n.style.transition = "";
          s.n.classList.remove("swiping");
        }, 160);
        if (Math.abs(s.dx) > 6) s.n._swiped = true;
      }
    },
    true,
  );
  document.addEventListener(
    "click",
    function (e) {
      var n = e.target.closest && e.target.closest("#pop .bnote");
      if ((n && n._swiped) || window.BELL_SWIPE) {
        if (n) n._swiped = false;
        e.stopImmediatePropagation();
        e.preventDefault();
      }
    },
    true,
  ); /* the click that ends a swipe does nothing else */
})();
function bellSeen() {
  try {
    return Number(localStorage.getItem("exaai-bell-seen")) || 0;
  } catch (e) {
    return 0;
  }
}
function bellMenu() {
  var f = JS.failed || [],
    seen = bellSeen();
  var h =
    '<div class="pmh bhead"><span>Notifications</span>' +
    (f.length ? '<button type="button" class="blink" data-bclear="all">Clear all</button>' : "") +
    "</div>" +
    (f.length
      ? f
          .slice(0, 5)
          .map(function (r) {
            var why = ((r.j.reason || [])[0] && plainWhy(r.j.reason[0])) || jstatus(r);
            return (
              '<div class="bnote" data-bid="' +
              r.id +
              '"><button type="button" class="bx" data-bclear="' +
              r.id +
              '" aria-label="Clear this notification" title="Clear">&times;</button><button type="button" class="two xmi' +
              (r.id > seen ? " unread" : "") +
              '" role="menuitem" data-jopen="' +
              r.id +
              '"><span class="pic"><svg class="ic" style="color:var(--bad)"><use href="#i-err"/></svg></span><span>' +
              esc(r.name) +
              ' failed <span class="muted">#' +
              r.id +
              '</span><span class="d">' +
              esc(why.length > 110 ? why.slice(0, 107) + "…" : why) +
              "</span></span></button></div>"
            );
          })
          .join("")
      : '<div class="pmh" style="text-transform:none;padding-bottom:12px">Nothing new. Failed jobs of the last 24 hours show here.</div>');
  if (f.length > 5 || f.length)
    h +=
      '<hr><button type="button" class="xmi" role="menuitem" data-tab="failed">Show all failed jobs' +
      (f.length > 5 ? " (" + f.length + ")" : "") +
      "</button>";
  try {
    if (f.length) localStorage.setItem("exaai-bell-seen", String(f[0].id));
  } catch (e) {}
  $("#bell-n").hidden = true;
  $("#bellbtn").setAttribute("aria-label", "Notifications");
  return h;
}
function drawNote(rows) {
  var f = rows
      .filter(function (r) {
        return r.st === "failed" && !r.fixed;
      })
      .sort(function (a, b) {
        return b.id - a.id;
      })[0],
    n = $("#fnote");
  if (!f || String(f.id) === JS.dismissed) {
    n.classList.add("gone");
    return;
  }
  var why =
    ((f.j.reason || [])[0] && plainWhy(f.j.reason[0])) ||
    FAIL_LABEL[f.j.state] ||
    "It stopped with exit code " + String(f.j.exit_code || "?").split(":")[0] + ".";
  $("#fnote-t").innerHTML = "<b>Job failed</b>" + esc(f.name) + " (#" + f.id + "): " + esc(why);
  $("#fnote-v").setAttribute("data-jopen", f.id);
  $("#fnote-x").setAttribute("data-id", f.id);
  n.classList.remove("gone");
}
function loadGpus() {
  fetch("api/gpus", { headers: { "X-Requested-With": "bhaskera" } })
    .then(function (r) {
      return r.json();
    })
    .then(function (d) {
      JS.gpus = d;
      drawNodes();
      keep("gpus", d);
    })
    .catch(function () {});
}
function expandHosts(list) {
  // Slurm's short form, gpu[001-003,007],cpu5 -> gpu001 gpu002 gpu003 gpu007 cpu5
  var out = [],
    re = /([^,\[]+)(?:\[([^\]]+)\])?/g,
    m;
  while ((m = re.exec(list))) {
    if (!m[1] && !m[2]) break;
    if (!m[2]) {
      out.push(m[1]);
      continue;
    }
    m[2].split(",").forEach(function (r) {
      var ab = r.split("-"),
        a = parseInt(ab[0], 10),
        b = ab.length > 1 ? parseInt(ab[1], 10) : a,
        w = ab[0].length;
      for (var i = a; i <= b && out.length < 5000; i++) {
        var t = String(i);
        while (t.length < w) t = "0" + t;
        out.push(m[1] + t);
      }
    });
    if (list.charAt(re.lastIndex) === ",") re.lastIndex++;
  }
  return out;
}
/* squares as large as the card allows: fill its width, at most about 150 px tall */

/* ---- Resizable side menu and side panels: drag their inner edge; the width is kept for next time. ---- */
(function () {
  var KEY = { navw: "exaai.navw", panw: "exaai.panw" },
    LIM = { navw: [160, 360], panw: [320, 960] },
    root = document.documentElement;
  function setW(k, w) {
    var l = LIM[k];
    if (k === "panw") l = [l[0], Math.max(l[0], Math.min(l[1], window.innerWidth - 420))];
    w = Math.round(Math.max(l[0], Math.min(l[1], w)));
    root.style.setProperty("--" + k, w + "px");
    return w;
  }
  Object.keys(KEY).forEach(function (k) {
    var v = parseInt(localStorage.getItem(KEY[k]) || "", 10);
    if (v) setW(k, v);
  });
  function edgeOf(e) {
    var sn = document.getElementById("sidenav"),
      b = document.body;
    if (sn && !b.classList.contains("rail") && !b.classList.contains("open") && !b.classList.contains("ropen")) {
      var r = sn.getBoundingClientRect();
      if (e.clientX <= r.right && e.clientX >= r.right - 6 && e.clientY >= r.top) return { k: "navw", el: sn };
    }
    var ps = [document.getElementById("panel"), document.getElementById("rpanel")];
    for (var i = 0; i < ps.length; i++) {
      var p = ps[i];
      if (!p || getComputedStyle(p).visibility === "hidden") continue;
      var q = p.getBoundingClientRect();
      if (q.width && e.clientX >= q.left && e.clientX <= q.left + 6 && e.clientY >= q.top && e.clientY <= q.bottom)
        return { k: "panw", el: p };
    }
    return null;
  }
  var drag = null;
  document.addEventListener(
    "pointerdown",
    function (e) {
      if (e.button !== 0) return;
      var d = edgeOf(e);
      if (!d) return;
      e.preventDefault();
      e.stopPropagation();
      drag = d;
      document.body.classList.add("edgedrag");
      try {
        e.target.setPointerCapture(e.pointerId);
      } catch (x) {}
    },
    true,
  );
  document.addEventListener("pointermove", function (e) {
    if (!drag) return;
    drag.w =
      drag.k === "navw"
        ? setW("navw", e.clientX - drag.el.getBoundingClientRect().left)
        : setW("panw", window.innerWidth - e.clientX);
  });
  document.addEventListener("pointerup", function () {
    if (!drag) return;
    if (drag.w) localStorage.setItem(KEY[drag.k], drag.w);
    drag = null;
    document.body.classList.remove("edgedrag");
    window.dispatchEvent(new Event("resize"));
  });
  document.addEventListener(
    "click",
    function (e) {
      if (document.body.classList.contains("edgedrag")) {
        e.stopPropagation();
        e.preventDefault();
      }
    },
    true,
  );
  document.addEventListener(
    "dblclick",
    function (e) {
      var d = edgeOf(e);
      if (!d) return;
      root.style.removeProperty("--" + d.k);
      localStorage.removeItem(KEY[d.k]);
      window.dispatchEvent(new Event("resize"));
    },
    true,
  );
})();
function fitNodes(n) {
  var g = $("#ngrid");
  if (!g || !n || !g.parentNode.clientWidth) return;
  var cs = getComputedStyle(g.parentNode),
    W = Math.max(60, g.parentNode.clientWidth - parseFloat(cs.paddingLeft || 0) - parseFloat(cs.paddingRight || 0)),
    H = 150,
    best = 4,
    cols = Math.max(1, Math.floor((W + 2) / 6));
  for (var sz = 16; sz >= 4; sz--) {
    var gap = sz >= 8 ? 2 : 1,
      c = Math.max(1, Math.floor((W + gap) / (sz + gap))),
      r = Math.ceil(n / c);
    if (r * (sz + gap) - gap <= H) {
      best = sz;
      cols = c;
      break;
    }
  }
  var gp = best >= 8 ? 2 : 1;
  g.style.gridTemplateColumns = "repeat(" + cols + "," + best + "px)";
  g.style.gap = gp + "px";
  g.classList.toggle("dense", best < 8);
}
window.addEventListener("resize", function () {
  var g = $("#ngrid");
  if (g) fitNodes(g.children.length);
});
/* The card also narrows when the side panel opens or the menu folds, without a window resize: fit the squares again then. */
if (window.ResizeObserver)
  window.addEventListener("DOMContentLoaded", function () {
    var g = $("#ngrid");
    if (g && g.parentNode) var t = 0;
    new ResizeObserver(function () {
      clearTimeout(t);
      t = setTimeout(function () {
        if (g.children.length) fitNodes(g.children.length);
      }, 260);
    }).observe(g.parentNode);
  }); /* once the panel has finished sliding, not on every frame of it */
document.addEventListener("change", function (e) {
  if (e.target && e.target.id === "npart") {
    try {
      localStorage.setItem("exa-npart", e.target.value);
    } catch (x) {}
    drawNodes();
  }
});
/* the partition shown when none was picked: the one the largest jobs go to (from the cluster profile), else the one with the most GPUs */
function defPart(ps) {
  var big = ps
    .filter(function (x) {
      return x.min_nodes != null;
    })
    .sort(function (a, b) {
      return b.min_nodes - a.min_nodes;
    })[0];
  return (
    big ||
    ps.slice().sort(function (a, b) {
      return b.gpus - a.gpus;
    })[0]
  );
}
function drawNodes() {
  var d = JS.gpus,
    ps = ((d && d.partitions) || []).filter(function (p) {
      return p.up && p.gpus;
    });
  if (!ps.length) {
    $("#nhd").removeAttribute("data-k");
    $("#nhd").textContent = d ? "No GPU partition found" : "Loading …";
    $("#ngrid").innerHTML = "";
    $("#ngrid")._h = "";
    $("#cfree").textContent = d ? "GPUs: not known" : "GPUs: asking…";
    return;
  }
  var want = "";
  try {
    want = localStorage.getItem("exa-npart") || "";
  } catch (e) {}
  var p =
    ps.filter(function (x) {
      return x.partition === want;
    })[0] || defPart(ps);
  var held = p.reserved_nodes || 0,
    total = p.free_nodes + held + p.busy_nodes + p.down_nodes;
  var mine = Math.min(
    p.busy_nodes,
    jrows()
      .filter(function (r) {
        return (r.st === "running" || r.st === "serving") && r.part === p.partition;
      })
      .reduce(function (a, r) {
        return a + r.nodes;
      }, 0),
  );
  var m = { me: mine, other: p.busy_nodes - mine, free: p.free_nodes, held: held, down: p.down_nodes },
    per = total > 128 ? 4 : 1,
    cells = [];
  var gpu = (p.gpus_per_node ? p.gpus_per_node + " × " : "") + (p.gpu_name || "GPU"),
    nn = p.node_names;
  var LBL = [
    ["me", "Your jobs"],
    ["other", "Other users"],
    ["free", "Idle"],
    ["held", "Reserved"],
    ["down", "Down or drained"],
  ];
  if (nn) {
    // real node names: each square names its nodes
    var own = {};
    jrows().forEach(function (r) {
      if ((r.st === "running" || r.st === "serving") && r.j && r.j.node_list)
        expandHosts(r.j.node_list).forEach(function (h) {
          own[h] = 1;
        });
    });
    var by = {
      me: (nn.busy || []).filter(function (h) {
        return own[h];
      }),
      other: (nn.busy || []).filter(function (h) {
        return !own[h];
      }),
      free: nn.free || [],
      held: nn.reserved || [],
      down: nn.down || [],
    };
    total = by.me.length + by.other.length + by.free.length + by.held.length + by.down.length;
    per = total > 512 ? Math.ceil(total / 512) : 1; // one square per node up to 512 nodes
    // squares in node order (gpu001, gpu002 …), each coloured by its node's state; a square of several nodes takes the most common state
    var all = [],
      name = {},
      rank = { me: 0, other: 1, held: 2, down: 3, free: 4 };
    LBL.forEach(function (k) {
      name[k[0]] = k[1];
      by[k[0]].forEach(function (h) {
        all.push([h, k[0]]);
      });
    });
    var key = function (h) {
      return h.replace(/\d+/g, function (d) {
        return ("0000000000" + d).slice(-10);
      });
    };
    all.sort(function (a, b) {
      var x = key(a[0]),
        y = key(b[0]);
      return x < y ? -1 : x > y ? 1 : 0;
    });
    for (var i = 0; i < all.length; i += per) {
      var grp = all.slice(i, i + per),
        cnt = {},
        best = null;
      grp.forEach(function (g) {
        cnt[g[1]] = (cnt[g[1]] || 0) + 1;
      });
      Object.keys(cnt).forEach(function (k) {
        if (best === null || cnt[k] > cnt[best] || (cnt[k] === cnt[best] && rank[k] < rank[best])) best = k;
      });
      cells.push([
        best,
        grp
          .map(function (g) {
            return g[0] + (per > 1 ? " (" + name[g[1]].toLowerCase() + ")" : "");
          })
          .join(", ") + (per > 1 ? "" : " · " + name[best]),
      ]);
    }
  } else
    LBL.forEach(function (k) {
      for (var i = 0; i < Math.round(m[k[0]] / per); i++)
        cells.push([k[0], k[1] + (per > 1 ? " · " + per + " nodes" : "")]);
    });
  fitNodes(cells.length);
  var grid = $("#ngrid"),
    html = cells
      .map(function (c, i) {
        return (
          '<div class="nd ' +
          c[0] +
          '" style="animation-delay:' +
          ((i % 16) * 12 + Math.floor(i / 16) * 30) +
          'ms" title="' +
          esc(c[1] + " · " + gpu) +
          '"></div>'
        );
      })
      .join("");
  if (grid._h !== html) {
    /* rebuilt only when a node changed; the cells fade in on the first draw only */
    if (grid._h != null) grid.classList.add("drawn");
    grid.innerHTML = html;
    grid._h = html;
  }
  $("#ngrid").setAttribute(
    "aria-label",
    "Nodes of " +
      p.partition +
      ": " +
      m.me +
      " yours, " +
      m.other +
      " other users, " +
      m.free +
      " idle, " +
      m.held +
      " reserved, " +
      m.down +
      " down",
  );
  var nk =
    ps
      .map(function (x) {
        return x.partition;
      })
      .join(",") +
    "|" +
    p.partition;
  if ($("#nhd").getAttribute("data-k") !== nk || !$("#nhdn")) {
    // rebuilt only when the partitions change: an open list stays open
    $("#nhd").innerHTML =
      (ps.length > 1
        ? '<select id="npart" aria-label="Partition shown">' +
          ps
            .map(function (x) {
              return "<option" + (x === p ? " selected" : "") + ">" + esc(x.partition) + "</option>";
            })
            .join("") +
          "</select>"
        : esc(p.partition)) + ' · <span id="nhdn"></span>';
    $("#nhd").setAttribute("data-k", nk);
  }
  $("#nhdn").textContent = total + " nodes";
  $("#nhd").title =
    p.partition +
    ": " +
    total +
    " nodes, " +
    (p.gpus_per_node ? p.gpus_per_node + " × " : "") +
    (p.gpu_name || "GPU") +
    " each";
  $("#n-per").textContent = per > 1 ? "1 square = " + per + " nodes" : "";
  $("#n-me").textContent = m.me;
  $("#n-ot").textContent = m.other;
  $("#n-fr").textContent = m.free;
  $("#n-rs").textContent = m.held;
  $("#n-dn").textContent = m.down;
  var big = defPart(ps);
  JS.gsum = {
    f: big.free_gpus,
    g: big.gpus,
    p: big.partition,
  }; /* Home shows the partition the largest jobs use, whatever the node map shows */
  if (state) renderSide();
  $("#cfree").innerHTML =
    "<b>" +
    big.free_gpus.toLocaleString() +
    '</b> free<span class="gof"> / ' +
    big.gpus.toLocaleString() +
    " GPUs</span>";
  var gf = $("#gmfill");
  if (gf) {
    var sh = big.gpus ? big.free_gpus / big.gpus : 0;
    gf.style.width = (sh > 0 ? Math.max(6, sh * 100) : 0).toFixed(1) + "%";
    gf.parentNode.classList.toggle("none", !big.free_gpus);
  }
  $("#gpubtn").removeAttribute("title");
}
function renderJobsPage() {
  var s = state || {},
    rows = jrows();
  drawKpis(rows);
  drawNote(rows);
  drawJobs(false);
  drawNodes();
  if (JS.sel != null && !jrow(JS.sel)) jselect(null);
  else if (JS.sel != null) drawPanel(true);
}
