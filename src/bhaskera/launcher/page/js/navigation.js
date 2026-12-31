/* ---- pages: Home, Train, Serve, Evaluate, Monitor (the address after # chooses one) ---- */
var PAGES = {
    home: "Jobs",
    overview: "Home",
    train: "Training",
    datasets: "Datasets",
    evaluate: "Evaluation",
    serve: "Inference",
    access: "API access",
    monitoring: "Monitoring",
    registry: "Models",
    cluster: "Cluster",
    mlflow: "MLflow",
  },
  pendingScroll = null;
function routeName() {
  return XROUTE();
}
function setTitle() {
  document.title = "ExaAI";
}
/* Magnetic page buttons: the buttons at the top right of a page lean a little toward the mouse when it comes near. */
(function () {
  if (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  var near = [],
    R = 24,
    MAX = 6,
    q = 0,
    last = null;
  function step() {
    q = 0;
    var e = last;
    if (!e) return;
    if (document.documentElement.classList.contains("calm")) e = { clientX: -999, clientY: -999 };
    var bs = document.querySelectorAll(".view:not([hidden]) .phead :is(.btn,.xbtn)");
    near.forEach(function (b) {
      b._keep = false;
    });
    bs.forEach(function (b) {
      var r = b.getBoundingClientRect();
      if (!r.width) return;
      var inside =
        e.clientX > r.left - R && e.clientX < r.right + R && e.clientY > r.top - R && e.clientY < r.bottom + R;
      if (inside) {
        var dx = e.clientX - (r.left + r.width / 2),
          dy = e.clientY - (r.top + r.height / 2);
        var tx = Math.max(-MAX, Math.min(MAX, dx * 0.18)),
          ty = Math.max(-MAX, Math.min(MAX, dy * 0.3));
        b.classList.add("mag");
        b.style.transform = "translate(" + tx.toFixed(1) + "px," + ty.toFixed(1) + "px)";
        b._keep = true;
        if (near.indexOf(b) < 0) near.push(b);
      }
    });
    near = near.filter(function (b) {
      if (b._keep) return true;
      b.classList.remove("mag");
      b.style.transform = "";
      return false;
    }); /* springs back */
  }
  document.addEventListener(
    "pointermove",
    function (e) {
      if (e.pointerType !== "mouse") return;
      last = e;
      if (!q) q = requestAnimationFrame(step);
    },
    { passive: true },
  );
  document.addEventListener("pointerleave", function () {
    last = { clientX: -999, clientY: -999 };
    step();
  });
})();
/* Skeleton handoff: a page or dialog that opens shows grey placeholders first, then fades into its content once that is ready. */
var SK_PAGE =
  '<div class="sc"><i class="hd"></i><div class="sr"><i class="in"></i><i class="in s"></i></div></div><div class="sc">' +
  Array(7).join('<div class="sr"><i></i><i class="s"></i><i class="s"></i><i class="s"></i></div>') +
  "</div>";
var SK_FORM = Array(5).join('<div class="sr"><i class="lb"></i></div><div class="sr"><i class="in"></i></div>');
function skelOn(host, top, html, ready) {
  if (!host || (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches)) return;
  var old = host.querySelector(":scope>.skel");
  if (old) old.remove();
  var pos0 = host.style.position;
  if (getComputedStyle(host).position === "static")
    host.style.position =
      "relative"; /* only while the placeholder shows: the job panel inside a page is placed against the content area */
  var bg = getComputedStyle(host).backgroundColor;
  if (!bg || bg === "rgba(0, 0, 0, 0)" || bg === "transparent") bg = getComputedStyle(document.body).backgroundColor;
  var d = document.createElement("div");
  d.className = "skel";
  d.setAttribute("aria-hidden", "true");
  d.style.top = top + "px";
  d.style.background = bg;
  d.innerHTML = html;
  host.appendChild(d);
  if (host.tagName !== "DIALOG") {
    d.style.bottom = "auto";
    d.style.height =
      Math.max(host.offsetHeight - top, innerHeight - host.getBoundingClientRect().top - top - 24) + "px";
  } /* a short page still gets a full skeleton */
  var t0 = performance.now();
  (function done() {
    if (ready && !ready() && performance.now() - t0 < 8000) return setTimeout(done, 80);
    setTimeout(
      function () {
        d.classList.add("out");
        setTimeout(function () {
          d.remove();
          if (!host.querySelector(":scope>.skel")) host.style.position = pos0;
        }, 220);
      },
      Math.max(0, 240 - (performance.now() - t0)),
    );
  })();
}
/* A placeholder only while the data is really missing, and only when it takes longer than 300 ms: content that is
   already here is shown at once (Carbon: skeletons are for a first load, never for a dialog that has its content). */
function skelIfSlow(host, top, html, ready) {
  if (ready()) return;
  setTimeout(function () {
    if (!ready() && !host.hidden && host.querySelector(":scope>.skel") == null) skelOn(host, top(), html, ready);
  }, 300);
}
(function () {
  var show = HTMLDialogElement.prototype.showModal;
  HTMLDialogElement.prototype.showModal = function () {
    show.apply(this, arguments);
    if (this.id !== "startbox") return; /* the other dialogs have everything they show */
    var head = this.querySelector(".dlg-head");
    skelIfSlow(
      this,
      function () {
        return head ? head.offsetHeight : 0;
      },
      SK_FORM,
      function () {
        return !!launchForm.opts;
      },
    );
  };
})();
var lastRoute = null;
function route() {
  var r = routeName(),
    pre = document.getElementById("preroute");
  if (pre) pre.remove();
  Array.prototype.forEach.call(document.querySelectorAll(".view"), function (v) {
    v.hidden = v.getAttribute("data-view") !== r;
  });
  if (r !== lastRoute) {
    lastRoute = r;
    var vw = document.querySelector('.view[data-view="' + r + '"]'),
      ph = vw && vw.querySelector(".phead, .ph");
    if (vw)
      skelIfSlow(
        vw,
        function () {
          return ph ? ph.offsetTop + ph.offsetHeight : 0;
        },
        SK_PAGE,
        function () {
          return !!state;
        },
      );
  }
  Array.prototype.forEach.call(document.querySelectorAll("#sidenav .ni"), function (g) {
    var on = g.getAttribute("data-nav") === r;
    g.classList.toggle("on", on);
    if (on) g.setAttribute("aria-current", "page");
    else g.removeAttribute("aria-current");
  });
  if (r !== "home" && JS.sel != null) jselect(null);
  closePop();
  document.body.classList.remove("nav");
  if (
    RS &&
    { data: "datasets", run: "train", model: "registry", mdir: "registry", eval: "evaluate", person: "access" }[
      RS.key.split("|")[0]
    ] !== r
  )
    sideClose();
  var ng = $("#ngrid");
  if (ng && ng.children.length) fitNodes(ng.children.length);
  setTitle();
  var sc = pendingScroll,
    t;
  pendingScroll = null;
  t = sc && document.querySelector(sc);
  if (t && !t.hidden) {
    if (t.tagName === "DETAILS") t.open = true;
    t.scrollIntoView({ block: "start" });
  } else $("#content").scrollTop = 0;
}
function go(page, scroll) {
  pendingScroll = scroll || null;
  var slug = XSLUG[page] || page;
  if (XCUR !== slug) {
    XCUR = slug;
    try {
      history.pushState(null, "", XBASE + slug + location.search);
    } catch (e) {}
  }
  route();
  window.dispatchEvent(new Event("xroute"));
} /* xroute: the page changed */
window.addEventListener("popstate", function () {
  var p = location.pathname.split("/");
  XCUR = p[p.length - 1];
  route();
  window.dispatchEvent(new Event("xroute"));
});
window.addEventListener("hashchange", function () {
  var h = /^#\/(\w*)/.exec(location.hash || "");
  if (!h) return;
  var pg = XFROM(h[1]);
  XCUR = "";
  try {
    history.replaceState(null, "", XBASE + XSLUG[pg] + location.search);
  } catch (e) {}
  go(pg);
}); /* an old #/page typed into an open tab */
/* Links written as #/page go through the same path, so the address never gets a # */
document.addEventListener("click", function (e) {
  var a = e.target.closest && e.target.closest('a[href^="#/"]');
  if (!a || e.defaultPrevented || e.ctrlKey || e.metaKey || e.shiftKey) return;
  e.preventDefault();
  go(XFROM(a.getAttribute("href").slice(2)));
});
window.addEventListener("xroute", function () {
  if (routeName() === "overview") setTimeout(drawHomeCharts, 0);
}); /* charts measure their card: draw when Home is shown */

/* ---- what the menus and the page cards offer: one definition for both ---- */
var MENU_ICONS = {
  funnel: '<svg viewBox="0 0 24 24"><path d="M4 5h16l-6 7v6l-4 2v-8z"/></svg>',
  split: '<svg viewBox="0 0 24 24"><path d="M4 12h6M10 12l4-6h6M10 12l4 6h6M17 3l3 3-3 3M17 15l3 3-3 3"/></svg>',
  tokens:
    '<svg viewBox="0 0 24 24"><rect x="3" y="8" width="5" height="8" rx="1"/><rect x="9.5" y="8" width="5" height="8" rx="1"/><rect x="16" y="8" width="5" height="8" rx="1"/></svg>',
  up: '<svg viewBox="0 0 24 24"><path d="M12 16V4M7 9l5-5 5 5M5 20h14"/></svg>',
  text: '<svg viewBox="0 0 24 24"><path d="M5 6h14M5 11h14M5 16h9"/></svg>',
  image:
    '<svg viewBox="0 0 24 24"><rect x="4" y="5" width="16" height="14" rx="2"/><circle cx="9" cy="10" r="1.6"/><path d="M5 17l5-4 4 3 3-2 3 3"/></svg>',
  data: '<svg viewBox="0 0 24 24"><ellipse cx="12" cy="6.5" rx="6.5" ry="2.5"/><path d="M5.5 6.5v11c0 1.4 2.9 2.5 6.5 2.5s6.5-1.1 6.5-2.5v-11M5.5 12c0 1.4 2.9 2.5 6.5 2.5s6.5-1.1 6.5-2.5"/></svg>',
  code: '<svg viewBox="0 0 24 24"><path d="M9 8l-4 4 4 4M15 8l4 4-4 4"/></svg>',
  play: '<svg viewBox="0 0 24 24"><path d="M8 5.5v13l11-6.5z"/></svg>',
  resume: '<svg viewBox="0 0 24 24"><path d="M4 12a8 8 0 1 0 3-6.2M4 4v4h4"/></svg>',
  chat: '<svg viewBox="0 0 24 24"><path d="M5 6h14a1 1 0 0 1 1 1v8a1 1 0 0 1-1 1h-8l-4 3v-3H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1z"/></svg>',
  box: '<svg viewBox="0 0 24 24"><path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z"/><path d="M4 7.5l8 4.5 8-4.5M12 12v9"/></svg>',
  bench: '<svg viewBox="0 0 24 24"><path d="M5 20V10M12 20V4M19 20v-7"/></svg>',
  compare:
    '<svg viewBox="0 0 24 24"><rect x="4" y="5" width="7" height="14" rx="1.5"/><rect x="13" y="9" width="7" height="10" rx="1.5"/></svg>',
  save: '<svg viewBox="0 0 24 24"><path d="M6 4h12v16l-6-4-6 4z"/></svg>',
  chart: '<svg viewBox="0 0 24 24"><path d="M4 19h16M6 15l4-5 3 3 5-7"/></svg>',
  nodes:
    '<svg viewBox="0 0 24 24"><circle cx="12" cy="5.5" r="2"/><circle cx="5.5" cy="18" r="2"/><circle cx="18.5" cy="18" r="2"/><path d="M12 7.5v4M12 11.5l-5 5M12 11.5l5 5"/></svg>',
  chip: '<svg viewBox="0 0 24 24"><rect x="7" y="7" width="10" height="10" rx="1.5"/><path d="M10 3v4M14 3v4M10 17v4M14 17v4M3 10h4M3 14h4M17 10h4M17 14h4"/></svg>',
  list: '<svg viewBox="0 0 24 24"><path d="M9 6h11M9 12h11M9 18h11M4.5 6h.01M4.5 12h.01M4.5 18h.01"/></svg>',
  book: '<svg viewBox="0 0 24 24"><path d="M5 5a2 2 0 0 1 2-2h12v16H7a2 2 0 0 0-2 2z"/><path d="M5 19V5"/></svg>',
  help: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="8.5"/><path d="M9.7 9.5a2.4 2.4 0 1 1 3.4 2.2c-.7.4-1.1.9-1.1 1.8M12 16.6h.01"/></svg>',
  folder:
    '<svg viewBox="0 0 24 24"><path d="M4 7a1 1 0 0 1 1-1h4l2 2h8a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1z"/></svg>',
  wrench: '<svg viewBox="0 0 24 24"><path d="M14.5 6.5a4 4 0 0 0 5 5L11 20a2.1 2.1 0 0 1-3-3z"/></svg>',
  logout: '<svg viewBox="0 0 24 24"><path d="M10 5H6a1 1 0 0 0-1 1v12a1 1 0 0 0 1 1h4M14 8l4 4-4 4M18 12H9"/></svg>',
};
function menuItem(o) {
  var inner =
      '<span class="mic">' +
      MENU_ICONS[o.ic] +
      '</span><span class="mt"><b>' +
      esc(o.t) +
      "</b>" +
      (o.d ? "<span>" + esc(o.d) + "</span>" : "") +
      "</span>",
    cls = "mi" + (o.cls ? " " + o.cls : "") + (o.off ? " off" : "");
  if (o.sub) {
    /* a card with a second link inside it (MLflow and its GPU charts) */
    var main = o.href
      ? '<a class="mi-main" href="' + esc(o.href) + '" target="_blank" rel="noopener">' + inner + "</a>"
      : '<span class="mi-main">' + inner + "</span>";
    var sub = o.sub.href
      ? '<a class="mi-sub" href="' + esc(o.sub.href) + '" target="_blank" rel="noopener">' + esc(o.sub.t) + "</a>"
      : '<span class="mi-sub off">' + esc(o.sub.t) + "</span>";
    return '<div class="' + cls + ' mi-two" role="menuitem">' + main + sub + "</div>";
  }
  if (o.href)
    return (
      '<a class="' +
      cls +
      '" role="menuitem" href="' +
      esc(o.href) +
      '"' +
      (o.href.charAt(0) === "#" ? "" : ' target="_blank" rel="noopener"') +
      ">" +
      inner +
      "</a>"
    );
  return (
    '<button type="button" class="' +
    cls +
    '" role="menuitem" ' +
    (o.attrs || "") +
    (o.off ? " disabled" : "") +
    ">" +
    inner +
    "</button>"
  );
}
function menuColumn(title, items) {
  return (
    '<div class="mcol">' +
    (title ? '<div class="mh">' + esc(title) + "</div>" : "") +
    (Array.isArray(items) ? items.map(menuItem).join("") : items) +
    "</div>"
  );
}
function cards(list) {
  return list
    .map(function (o) {
      return menuItem(Object.assign({ cls: "acard" }, o));
    })
    .join("");
}
var DOCS_SOURCE = "https://github.com/CDACIndia/ExaAI";
function offer() {
  var s = state || {},
    o = pathOpts || {},
    pl = s.portal || {},
    jobs = s.jobs || [],
    offers = {};
  var ready = (o.recipes || []).filter(function (r) {
    return r.ready || r.shared;
  }).length;
  var run = jobs.filter(function (j) {
    return j.linked && (j.kind || "train") === "train";
  })[0];
  var refs = [];
  (regModels || []).forEach(function (m) {
    (m.refs || []).forEach(function (v) {
      refs.push({ m: m.name, v: v });
    });
  });
  offers.text = {
    ic: "text",
    t: "Language model",
    d: "Fine-tune an LLM on text",
    attrs: 'data-open="recipe" data-ckind="text"',
  };
  offers.image = {
    ic: "image",
    t: "Multimodal model",
    d: "Fine-tune on images, video or audio with text",
    attrs: 'data-open="recipe" data-ckind="multimodal"',
  };
  offers.prep = {
    ic: "tokens",
    t: "Tokenize data",
    d: "Turn raw files into training data once, for every recipe to reuse",
    attrs: 'data-open="recipe" data-mode="raw"',
  };
  offers.train = {
    ic: "play",
    t: "From a saved recipe",
    d: ready ? ready + (ready === 1 ? " recipe is ready" : " recipes are ready") : "Pick a recipe and the nodes",
    attrs: 'data-open="train"',
  };
  offers.sweep = {
    ic: "list",
    t: "Hyperparameter sweep",
    d: "One run per learning rate or rank, compared side by side",
    attrs: 'data-open="sweep"',
  };
  offers.resume = {
    ic: "resume",
    t: "Resume from checkpoint",
    d: "Continue a stopped run where it left off",
    attrs: 'data-open="resume"',
  };
  var chatReady = jobs.some(function (j) {
    return j.kind === "serve" && j.state === "RUNNING" && j.serve && j.serve.ready;
  }); /* an endpoint is up: its chat; else start one */
  offers.saved = refs.slice(0, 5).map(function (x) {
    var base = (x.v.base_model || "").split("/").filter(Boolean).pop() || "",
      al = (x.v.aliases || []).join(", ");
    return {
      ic: "box",
      t: x.m + ":" + x.v.version,
      d: [base, al].filter(Boolean).join(" · ") || "saved model",
      attrs: 'data-open="serve" data-run="' + esc(x.v.run_id) + '"',
    };
  });
  offers.dataadd = {
    ic: "folder",
    t: "Add a folder",
    d: "Give files on the cluster a name and a version",
    attrs: 'data-act="data-register"',
  };
  offers.datatok = {
    ic: "folder",
    t: "Add tokenized data",
    d: "A folder that Tokenize wrote, ready for training",
    attrs: 'data-act="data-register-tok"',
  };
  offers.bench = {
    ic: "bench",
    t: "Benchmark",
    d: "Standard tests or your own, on one or several models",
    attrs: 'data-open="eval"',
  };
  offers.register = {
    ic: "save",
    t: "Register model",
    d: "Keep a trained model under a name and version",
    attrs: 'data-open="register"',
  };
  offers.owntest = {
    ic: "list",
    t: "Add a test of your own",
    d: "Turn a file of questions and answers into a test",
    attrs: 'data-open="eval" data-own="open"',
  };
  offers.recommend = {
    ic: "wrench",
    t: "Estimate resources",
    d: "Method, GPUs and nodes for a model size",
    attrs: 'data-open="tools" data-tool="recommend"',
  };
  offers.modeladd = {
    ic: "folder",
    t: "Add a folder",
    d: "A model already on the cluster, or one you removed",
    attrs: 'data-act="model-add"',
  };
  offers.export = {
    ic: "box",
    t: "Save as full model",
    d: "Your trained adapter plus its base model, as one model that runs on its own",
    attrs: 'data-open="tools" data-tool="export"',
  };
  offers.clean = {
    ic: "funnel",
    t: "Clean and filter data",
    d: "Drop broken rows and duplicates, mask personal data",
    attrs: 'data-open="tools" data-tool="clean"',
  };
  offers.split = {
    ic: "split",
    t: "Split data",
    d: "Make training, validation and test parts",
    attrs: 'data-open="tools" data-tool="split"',
  };
  offers.judge = {
    ic: "compare",
    t: "LLM judge",
    d: "A stronger model scores the answers, or code tests check them",
    attrs: 'data-open="tools" data-tool="judge"',
  };
  offers.mlflow = {
    ic: "chart",
    t: "MLflow",
    d: "Experiments, runs, the model registry and the GPU charts",
    href: MLFLOW,
    off: PROXY && !pl.mlflow,
    sub: PROXY
      ? null
      : {
          t: run ? "GPU charts (Grafana) of job #" + run.id : "GPU charts (Grafana): open while a training job runs",
          href: run ? "http://grafana-" + run.id + ".localhost:" + PORT + "/" : "",
        },
  };
  /* every part of MLflow, one entry each (the Ray Dashboard and GPU charts of a job are on its card) */
  var last = (s.runs || []).filter(function (r) {
    return r.run_id && r.experiment_id;
  });
  offers.mlpages =
    PROXY && !pl.mlflow
      ? []
      : [
          {
            ic: "chart",
            t: "Experiments and runs",
            d: "Every run with its settings and results",
            href: MLFLOW + "#/experiments",
          },
          { ic: "box", t: "Model registry", d: "Registered models, versions and aliases", href: MLFLOW + "#/models" },
          last.length > 1
            ? {
                ic: "compare",
                t: "Compare runs",
                d: "The last " + Math.min(5, last.length) + " runs side by side",
                href: mlCompare(last.slice(0, 5)),
              }
            : null,
          last.length
            ? { ic: "chart", t: "Loss curves", d: "Latest run: " + last[0].name, href: mlRun(last[0], "model-metrics") }
            : null,
          last.length
            ? {
                ic: "chip",
                t: "GPU and memory",
                d: "Latest run: system metrics while it trained",
                href: mlRun(last[0], "system-metrics"),
              }
            : null,
          last.length
            ? {
                ic: "folder",
                t: "Artifacts",
                d: "Latest run: recipe, logs and saved adapter",
                href: mlRun(last[0], "artifacts"),
              }
            : null,
        ].filter(Boolean);
  offers.files =
    PROXY && pl.files ? { ic: "folder", t: "Files", d: "Your run folder in the portal", href: pl.files } : null;
  offers.active =
    PROXY && pl.jobs ? { ic: "list", t: "Active jobs", d: "The portal's own job list", href: pl.jobs } : null;
  offers.refs = refs.length;
  return offers;
}
/* Cancel in a dialog's footer does what its close icon does */
document.addEventListener("click", function (e) {
  var b = e.target.closest && e.target.closest("[data-dlg-cancel]");
  if (!b) return;
  var d = b.closest("dialog"),
    x = d && d.querySelector(".dlg-x");
  if (x) x.click();
  else if (d) d.close();
});
