$("#content").addEventListener(
  "scroll",
  function () {
    if (popFor) closePop();
  },
  { passive: true },
);
if (document.fonts)
  document.fonts.ready.then(function () {
    cink($("#stabs"));
    cink($("#panel .ptabs"));
  });
function saveNav() {
  try {
    localStorage.setItem(
      "exaai-nav2",
      JSON.stringify(
        Array.prototype.map.call(document.querySelectorAll("#sidenav .ng"), function (g) {
          return g.classList.contains("closed") ? 0 : 1;
        }),
      ),
    );
  } catch (e) {}
}
(function () {
  try {
    var v = JSON.parse(localStorage.getItem("exaai-nav2") || "null");
    if (v)
      document.querySelectorAll("#sidenav .ng").forEach(function (g, i) {
        if (v[i] != null) {
          g.classList.toggle("closed", !v[i]);
          g.querySelector(".ngh").setAttribute("aria-expanded", !!v[i]);
        }
      });
  } catch (e) {}
})();
loadGpus();
setInterval(loadGpus, 30000);

route(); /* the page opened at an address like #/serve shows that page, not the home page */
/* a reload shows the last answers at once (kept for this tab only), then the fresh ones replace them */
(function () {
  var st = kept("state"),
    g = kept("gpus"),
    o = kept("launch");
  try {
    if (o) {
      regModels = o.models || [];
      pathOpts = o;
      renderModels();
      renderMenus();
      renderData();
    }
  } catch (e) {}
  try {
    if (st) {
      state = st;
      render();
    }
  } catch (e) {}
  try {
    if (g) {
      JS.gpus = g;
      drawNodes();
    }
  } catch (e) {}
})();
refresh();
loadModels();
pollTask();
setInterval(function () {
  loadModels();
  if (!TASKS.some(live)) pollTask();
}, 30000);
setInterval(refresh, 8000);
setInterval(function () {
  clock();
  tickTimes();
}, 1000);

/* clearing: a cross in each search box, and "Clear filters" when any filter of a list is set */
["gsearch", "jq", "mq", "dq"].forEach(function (id) {
  var i = $("#" + id);
  if (!i) return;
  var x = document.createElement("button");
  x.type = "button";
  x.className = "sx";
  x.hidden = true;
  x.setAttribute("aria-label", "Clear search");
  x.textContent = "\u00d7";
  i.parentNode.insertBefore(x, i.nextSibling);
  x.addEventListener("click", function (e) {
    e.preventDefault();
    i.value = "";
    i.dispatchEvent(new Event("input", { bubbles: true }));
    i.focus();
  });
  i.addEventListener("input", function () {
    x.hidden = !i.value;
  });
});
function fclrOn(k) {
  if (k === "j") return !!(JS.q || JS.tab !== "all" || JS.kinds.length);
  if (k === "r") return !!(query || filter);
  return !!(RF[k].q || RF[k].tab !== "all" || RF[k].src.length);
}
function fclrSync() {
  Array.prototype.forEach.call(document.querySelectorAll("[data-fclr]"), function (b) {
    b.hidden = !fclrOn(b.getAttribute("data-fclr"));
  });
}
function fclrDo(k) {
  var sx = function (id) {
    var i = $("#" + id);
    i.value = "";
    var x = i.nextSibling;
    if (x && x.className === "sx") x.hidden = true;
  };
  if (k === "j") {
    JS.q = "";
    sx("jq");
    JS.tab = "all";
    JS.kinds = [];
    kindLabel();
    JS.page = 0;
    drawJobs(true);
  } else if (k === "r") {
    query = "";
    $("#q").value = "";
    filter = "";
    PG.r = 0;
    Array.prototype.forEach.call($("#filter").querySelectorAll("button"), function (x) {
      x.setAttribute("aria-pressed", x.getAttribute("data-f") === "" ? "true" : "false");
      x.classList.toggle("on", x.getAttribute("data-f") === "");
    });
    if (state) renderRuns();
  } else {
    RF[k] = { q: "", tab: "all", src: [] };
    sx(k + "q");
    rfDraw(k);
  }
  fclrSync();
}
document.addEventListener("click", function (e) {
  var b = e.target.closest && e.target.closest("[data-fclr]");
  if (b) {
    fclrDo(b.getAttribute("data-fclr"));
    setTimeout(function () {
      try {
        FSEARCH.forEach(function (id) {
          var el = document.getElementById(id);
          if (el && !el.value) localStorage.removeItem("exa-fq-" + id);
        });
        document.querySelectorAll(".tabs[id]").forEach(function (c) {
          var f = c.querySelector("button");
          if (f && f.classList.contains("on")) localStorage.removeItem("exa-ft-" + c.id);
        });
      } catch (x) {}
    }, 0);
    return;
  }
  setTimeout(fclrSync, 0);
});
document.addEventListener("input", function () {
  setTimeout(fclrSync, 0);
});
document.addEventListener("change", function () {
  setTimeout(fclrSync, 0);
});
/* GPUs free on the cluster: asked for when the button is opened, from sinfo through the page's server. */
function renderGpus(d) {
  var rows = d.partitions || [];
  if (!rows.length)
    return (
      '<b>Free GPUs</b><p class="muted" style="margin:6px 0 0">' + esc(d.error || "No GPU partitions found.") + "</p>"
    );
  return (
    '<div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:6px"><b>Free GPUs now</b><span class="muted">from Slurm</span></div>' +
    "<table><thead><tr><th>Partition</th><th>Free GPUs</th><th>Free nodes</th><th>Busy</th><th>Reserved</th><th>Down</th><th>GPUs / node</th></tr></thead><tbody>" +
    rows
      .map(function (r) {
        return (
          "<tr" +
          (r.up ? "" : ' class="zero" title="Partition is not up"') +
          '><td class="mono">' +
          esc(r.partition) +
          (r.up ? "" : " (down)") +
          "</td>" +
          '<td class="free' +
          (r.free_gpus ? "" : " zero") +
          '">' +
          r.free_gpus +
          '<span class="muted"> / ' +
          r.gpus +
          "</span></td><td>" +
          r.free_nodes +
          "</td><td>" +
          r.busy_nodes +
          "</td><td>" +
          (r.reserved_nodes || 0) +
          "</td><td>" +
          r.down_nodes +
          "</td><td>" +
          r.gpus_per_node +
          "</td></tr>"
        );
      })
      .join("") +
    '</tbody></table><p class="muted" style="margin:8px 0 0;font-size:12.5px">Counts whole idle nodes; reserved nodes are held for a reservation and are not free. Partitions share nodes, so the same GPU can appear in more than one row.</p>'
  );
}
(function () {
  var btn = $("#gpubtn"),
    pop = $("#gpupop");
  if (!btn) return;
  function close() {
    pop.hidden = true;
    btn.setAttribute("aria-expanded", "false");
  }
  btn.addEventListener("click", function (e) {
    e.stopPropagation();
    if (!pop.hidden) {
      if (e.isTrusted && btn._hov && Date.now() - btn._hov < 1500) return;
      return close();
    }
    pop.hidden = false;
    btn.setAttribute("aria-expanded", "true");
    pop.innerHTML = '<span class="muted">Updating…</span>';
    fetch("api/gpus", { headers: { "X-Requested-With": "bhaskera" } })
      .then(function (r) {
        return r.json();
      })
      .then(function (d) {
        if (!pop.hidden) pop.innerHTML = renderGpus(d);
      })
      .catch(function () {
        pop.innerHTML = '<span class="muted">Could not ask the cluster.</span>';
      });
  });
  document.addEventListener("click", function (e) {
    if (!pop.hidden && !e.target.closest(".gpuw")) close();
  });
  var w = btn.closest(".gpuw"),
    ht = 0; /* opens when the mouse rests on it, like the other menus */
  w.addEventListener("pointerenter", function (e) {
    if (e.pointerType !== "mouse") return;
    clearTimeout(ht);
    if (pop.hidden)
      ht = setTimeout(function () {
        if (pop.hidden && w.matches(":hover")) {
          btn.click();
          btn._hov = Date.now();
        }
      }, 120);
  });
  w.addEventListener("pointerleave", function (e) {
    if (e.pointerType !== "mouse") return;
    clearTimeout(ht);
    ht = setTimeout(function () {
      if (!w.matches(":hover")) close();
    }, 300);
  });
  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape" && !pop.hidden) {
      close();
      btn.focus();
    }
  });
})();
