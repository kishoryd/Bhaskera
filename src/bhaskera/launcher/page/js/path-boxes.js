/* The help under each field goes into a circled i beside its label, shown on hover or focus: the form stays short. Help that is
   live state (an id), a warning, or that holds its own controls stays where it is, and rows without a control keep their text. */
/* Path boxes (data-path="dir|data|file") suggest folders and files: the usual starting folders when empty, then what is inside the
   folder typed so far. One shared list, filled as you type, so a path is picked instead of copied from a terminal. */
var pathTimer = null,
  pathAsked = "",
  pathEl = null,
  pathSel = -1;
/* The page's own list under the box (the browser's datalist popup is dark, huge and opens beside the dialog on some systems). */
function pathPop() {
  var p = $("#pathpop");
  if (!p) {
    p = document.createElement("div");
    p.id = "pathpop";
    p.className = "pathpop";
    p.setAttribute("role", "listbox");
    p.addEventListener("mousedown", function (e) {
      var o = e.target.closest("[data-pv]");
      if (!o) return;
      e.preventDefault();
      pickPath(o.getAttribute("data-pv"));
    });
  }
  return p;
}
function hidePaths() {
  var p = $("#pathpop");
  if (p) p.hidden = true;
  pathSel = -1;
}
function pickPath(v) {
  if (!pathEl) return;
  pathEl.value = v;
  pathEl.focus();
  hidePaths();
  var listBox = pathEl.hasAttribute("data-list");
  pathEl.dispatchEvent(new Event("input", { bubbles: true }));
  pathEl.dispatchEvent(new Event("change", { bubbles: true })); /* a folder: its contents come next */
  if (listBox) hidePaths();
}
/* The list is placed from the box's position on the screen, inside the open dialog (or the page), so it sits exactly under the box,
   as wide as the box, and follows it when the dialog scrolls. Above the box when there is no room below. */
function placePaths() {
  var p = $("#pathpop");
  if (!p || p.hidden || !pathEl) return;
  var r = pathEl.getBoundingClientRect(),
    below = innerHeight - r.bottom - 12,
    above = r.top - 12,
    up = below < 160 && above > below;
  if (r.bottom < 0 || r.top > innerHeight) {
    hidePaths();
    return;
  }
  p.style.left = Math.round(r.left) + "px";
  p.style.width = Math.round(r.width) + "px";
  p.style.maxHeight = Math.max(120, Math.min(280, up ? above : below)) + "px";
  if (up) {
    p.style.top = "";
    p.style.bottom = Math.round(innerHeight - r.top + 4) + "px";
  } else {
    p.style.bottom = "";
    p.style.top = Math.round(r.bottom + 4) + "px";
  }
}
function showPaths(el, paths) {
  var p = pathPop(),
    host = el.closest("dialog") || document.body;
  if (p.parentNode !== host) host.appendChild(p);
  if (!paths.length || document.activeElement !== el) {
    hidePaths();
    return;
  }
  var q = el.value,
    ql = q.toLowerCase();
  p.innerHTML = paths
    .slice(0, 200)
    .map(function (it, k) {
      var v = typeof it === "string" ? it : it.v,
        t = typeof it === "string" ? "" : it.t || "",
        m = q && v.toLowerCase().indexOf(ql) === 0;
      return (
        '<div class="po' +
        (k === pathSel ? " on" : "") +
        '" role="option" data-pv="' +
        esc(v) +
        '">' +
        (m ? "<b>" + esc(v.slice(0, q.length)) + "</b>" + esc(v.slice(q.length)) : esc(v)) +
        (t && t !== v ? '<span class="pt">' + esc(t) + "</span>" : "") +
        "</div>"
      );
    })
    .join("");
  p.classList.toggle("mono", el.hasAttribute("data-path"));
  p.hidden = false;
  placePaths();
}
/* Boxes with a list of known values (models, dataset names, aliases, sweep options) use the same list as the path boxes, filtered as
   you type, instead of the browser's own popup. */
function listHints(el) {
  var id = el.getAttribute("list") || el.getAttribute("data-list"),
    dl = id && document.getElementById(id);
  if (!dl) return;
  if (el.getAttribute("list")) {
    el.setAttribute("data-list", id);
    el.removeAttribute("list");
    el.setAttribute("autocomplete", "off");
  }
  pathEl = el;
  pathSel = -1;
  var q = el.value.toLowerCase(),
    items = Array.prototype.map.call(dl.options, function (o) {
      return { v: o.value, t: o.textContent.trim() };
    });
  showPaths(
    el,
    items.filter(function (it) {
      return !q || it.v.toLowerCase().indexOf(q) >= 0 || it.t.toLowerCase().indexOf(q) >= 0;
    }),
  );
}
window.addEventListener("scroll", placePaths, true);
window.addEventListener("resize", placePaths);
function pathHints(el) {
  pathEl = el;
  el.removeAttribute("list");
  el.setAttribute("autocomplete", "off");
  var q = el.value,
    kind = el.getAttribute("data-path") || "dir",
    key = kind + "|" + q;
  if (key === pathAsked) {
    return;
  }
  pathAsked = key;
  fetch("api/paths?kind=" + encodeURIComponent(kind) + "&q=" + encodeURIComponent(q), { cache: "no-store" })
    .then(function (r) {
      return r.json();
    })
    .then(function (j) {
      if (pathAsked !== key) return;
      pathSel = -1;
      showPaths(el, j.paths || []);
    })
    .catch(function () {});
}
document.addEventListener("focusin", function (e) {
  var el = e.target;
  if (!el.matches) return;
  if (el.matches("input[data-path]")) {
    pathAsked = "";
    pathHints(el);
  } else if (el.matches("input[list],input[data-list]")) listHints(el);
});
document.addEventListener("focusout", function (e) {
  if (e.target === pathEl)
    setTimeout(function () {
      if (document.activeElement !== pathEl) hidePaths();
    }, 120);
});
document.addEventListener("input", function (e) {
  var el = e.target;
  if (!el.matches) return;
  if (el.matches("input[data-path]")) {
    clearTimeout(pathTimer);
    pathTimer = setTimeout(function () {
      pathHints(el);
    }, 180);
  } else if (el.matches("input[data-list]") && el === pathEl && e.isTrusted) listHints(el);
});
document.addEventListener(
  "keydown",
  function (e) {
    var p = $("#pathpop");
    if (!p || p.hidden || e.target !== pathEl) return;
    var os = p.querySelectorAll(".po");
    if (!os.length) return;
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      pathSel = (pathSel + (e.key === "ArrowDown" ? 1 : -1) + os.length) % os.length;
      Array.prototype.forEach.call(os, function (o, k) {
        o.classList.toggle("on", k === pathSel);
      });
      os[pathSel].scrollIntoView({ block: "nearest" });
    } else if (e.key === "Enter" && pathSel >= 0) {
      e.preventDefault();
      pickPath(os[pathSel].getAttribute("data-pv"));
    } else if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      hidePaths();
    }
  },
  true,
);
function ti(t) {
  return (
    '<span class="tip" tabindex="0" role="button" aria-label="What this means"><b aria-hidden="true">i</b><span class="tipbox" role="tooltip"><span class="tp">' +
    t +
    "</span></span></span>"
  );
}
function tipify(root) {
  Array.prototype.forEach.call(root.querySelectorAll(".srow,.dlrow"), function (row) {
    var lbl = row.querySelector(":scope > label.lbl, :scope > .lbl, :scope > label");
    if (!lbl || lbl.querySelector(".tip")) return;
    if (!row.querySelector("input,select,textarea,.chips button")) return;
    var subs = Array.prototype.filter.call(row.querySelectorAll(":scope > .sub"), function (x) {
      return (
        !x.id &&
        !x.className.match(/warn|bad|keep/) &&
        x.textContent.trim() &&
        !x.querySelector("input,select,button,textarea,a")
      );
    });
    if (!subs.length) return;
    var tip = document.createElement("span");
    tip.className = "tip";
    tip.tabIndex = 0;
    tip.setAttribute("role", "button");
    tip.setAttribute("aria-label", "What this means");
    var box = document.createElement("span");
    box.className = "tipbox";
    box.setAttribute("role", "tooltip");
    subs.forEach(function (x) {
      var p = document.createElement("span");
      p.className = "tp";
      p.innerHTML = x.innerHTML;
      box.appendChild(p);
      x.remove();
    });
    tip.innerHTML = '<b aria-hidden="true">i</b>';
    tip.appendChild(box);
    tip.addEventListener("click", function (e) {
      e.preventDefault();
      e.stopPropagation();
    }); /* a click on the i never ticks the label's control */
    if (lbl.classList.contains("req")) {
      var st = document.createElement("span");
      st.className = "reqs";
      st.setAttribute("aria-hidden", "true");
      st.textContent = "*";
      lbl.appendChild(st);
      lbl.classList.add("tipped");
    } /* the star sits by the name, before the i */
    lbl.appendChild(tip);
  });
}
