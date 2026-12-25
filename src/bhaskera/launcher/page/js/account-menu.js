/* Settings in the account menu. Each one is kept in this browser only. */
function setOn(k) {
  try {
    if (k === "dark") return isDark();
    if (k === "charts") {
      var c = document.getElementById("home-charts");
      return !c || c.checked;
    }
    if (k === "notify")
      return (
        localStorage.getItem("exaai.notify") !== "off" &&
        "Notification" in window &&
        Notification.permission === "granted"
      );
    if (k === "calm") return localStorage.getItem("exaai.calm") === "1";
    if (k === "hover") return localStorage.getItem("exaai.hoverMenus") !== "off";
  } catch (e) {}
  return false;
}
function settingsHtml() {
  var row = function (k, t, tip) {
    return (
      '<label class="tgl" title="' +
      esc(tip) +
      '"><input type="checkbox" role="switch" data-set="' +
      k +
      '"' +
      (setOn(k) ? " checked" : "") +
      '><span class="tgl-t" aria-hidden="true"></span><span>' +
      esc(t) +
      "</span></label>"
    );
  };
  return (
    '<div class="pmh">Settings</div><div class="psets">' +
    row("dark", "Dark theme", "Switch between the light and dark look") +
    row("charts", "Charts on Home", "Show the two charts on the Home page") +
    row(
      "notify",
      "Alert when a job ends",
      "A desktop notification when one of your jobs finishes or fails, while this page is open",
    ) +
    row("hover", "Open menus on hover", "Menus open when the mouse rests on them; turn off to open them by clicking") +
    row("calm", "Less motion", "Turn off animations and sliding effects") +
    '<button type="button" class="pslink" data-setact="filters" title="Pages open with all items shown again">Forget saved filters</button></div>'
  );
}
function applyCalm() {
  document.documentElement.classList.toggle("calm", setOn("calm"));
}
applyCalm();
document.addEventListener("change", function (e) {
  var i = e.target;
  if (!i.matches || !i.matches("#pop [data-set]")) return;
  var k = i.getAttribute("data-set"),
    v = i.checked;
  try {
    if (k === "dark") {
      if (v !== isDark()) {
        window.KEEP_POP = 1;
        try {
          $("#theme").click();
        } finally {
          window.KEEP_POP = 0;
        }
      }
    } else if (k === "charts") {
      var c = document.getElementById("home-charts");
      if (c && c.checked !== v) {
        c.checked = v;
        c.dispatchEvent(new Event("change"));
      }
    } else if (k === "calm") {
      localStorage.setItem("exaai.calm", v ? "1" : "0");
      applyCalm();
    } else if (k === "hover") {
      localStorage.setItem("exaai.hoverMenus", v ? "on" : "off");
    } else if (k === "notify") {
      localStorage.setItem("exaai.notify", v ? "on" : "off");
      if (v) {
        if (!("Notification" in window)) {
          i.checked = false;
          toast("This browser cannot show desktop alerts.");
        } else if (Notification.permission === "denied") {
          i.checked = false;
          toast(
            "The browser blocks alerts for this page. Allow notifications in the site settings, then turn this on again.",
          );
        } else if (Notification.permission === "default") {
          localStorage.setItem("exaai.notifyAsked", "1");
          Notification.requestPermission().then(function (r) {
            i.checked = r === "granted";
            if (r !== "granted") toast("Alerts stay off: the browser did not allow them.");
          });
        }
      }
    }
  } catch (x) {}
});
document.addEventListener("click", function (e) {
  var b = e.target.closest && e.target.closest("#pop [data-setact=filters]");
  if (!b) return;
  try {
    Object.keys(localStorage).forEach(function (k) {
      if (k.indexOf("exa-fq-") === 0 || k.indexOf("exa-ft-") === 0) localStorage.removeItem(k);
    });
  } catch (x) {}
  if (b._t) clearTimeout(b._t);
  else b._h = b.textContent;
  b.textContent = "Forgotten";
  b.classList.add("done");
  b._t = setTimeout(function () {
    b.textContent = b._h;
    b.classList.remove("done");
    b._t = 0;
  }, 1400);
});
function renderMenus() {
  var offers = offer(),
    s = state || {},
    ok = function (a) {
      return a.filter(Boolean);
    };
  var base = /^https?:\/\//.test(s.docs_url || "") ? s.docs_url : "";
  MENUS.docs =
    popGroup("Learn", [
      { ic: "book", t: "User manual", d: "Everything, with commands", href: base || "#", off: !base },
      {
        ic: "play",
        t: "Getting started",
        d: "From data to a model you can use",
        href: base ? base + "workflow/" : "#",
        off: !base,
      },
      { ic: "help", t: "Glossary", d: "What a recipe, an adapter or a step is", attrs: 'data-dialog="guide"' },
    ]) +
    "<hr>" +
    popGroup("Reference", [
      {
        ic: "text",
        t: "Recipes and methods",
        d: "QLoRA, DDP, FSDP2, HSDP, Pipeline",
        href: base ? base + "recipes/" : "#",
        off: !base,
      },
      {
        ic: "box",
        t: "Models and registry",
        d: "Save, name and find your models",
        href: base ? base + "registry/" : "#",
        off: !base,
      },
      {
        ic: "wrench",
        t: "Troubleshooting",
        d: "Where it breaks and what to do",
        href: base ? base + "troubleshooting/" : "#",
        off: !base,
      },
      { ic: "code", t: "Source code", d: "The project on GitHub", href: DOCS_SOURCE },
    ]);
  var pl = s.portal || {};
  $("#nav-docs").href = base || "#";
  $("#nver").textContent = "ExaAI " + (s.version || "");
  var wd = s.workdir || "",
    others = (s.workdirs || [])
      .filter(function (p) {
        return p !== wd;
      })
      .slice(0, 4),
    base_ = function (p) {
      return p.split("/").filter(Boolean).pop() || p;
    };
  /* account menu: who, the run folder (click copies the path), settings, then two actions */
  var frow = function (p, act, tip, sub) {
    return (
      '<button type="button" class="xmi arow" role="menuitem" data-act="' +
      act +
      '" data-path="' +
      esc(p) +
      '" title="' +
      esc(tip) +
      '">' +
      '<span class="pic">' +
      MENU_ICONS.folder +
      '</span><span class="am"><b>' +
      esc(base_(p)) +
      '</b><span class="ap">' +
      esc(sub || p) +
      "</span></span>" +
      (act === "wd-copy" ? '<span class="acp" aria-hidden="true">' + ic("copy") + "</span>" : "") +
      "</button>"
    );
  };
  var folders = wd
    ? '<div class="pmh">Run folder</div>' +
      frow(wd, "wd-copy", "Copy the path: " + wd) +
      (others.length
        ? '<div class="pmh">Recent folders</div>' +
          others
            .map(function (p) {
              return frow(p, "wd-open", "Copies the command that opens a second page on " + p);
            })
            .join("")
        : "")
    : "";
  var urow = function (icn, t, tip, attrs) {
    return (
      '<button type="button" class="xmi arow one" role="menuitem" ' +
      attrs +
      ' title="' +
      esc(tip) +
      '"><span class="pic">' +
      MENU_ICONS[icn] +
      "</span><span>" +
      esc(t) +
      "</span></button>"
    );
  };
  var un = String(s.user || "");
  MENUS.user =
    '<div class="acct"><div class="ahead"><span class="aav" aria-hidden="true">' +
    esc(un.charAt(0).toUpperCase() || "?") +
    '</span><span class="aid"><b>' +
    esc(un) +
    "</b><span>" +
    esc(s.cluster || "") +
    "</span></span></div>" +
    folders +
    (folders ? "<hr>" : "") +
    settingsHtml() +
    "<hr>" +
    urow("save", "Hugging Face access", "Your key, for private and gated repositories", 'data-act="dl-access"') +
    urow(
      "logout",
      "Log out",
      PROXY ? "Sign out of the portal" : "Stop this page; your jobs keep running",
      'data-act="logout"',
    ) +
    "</div>";
  var groupHeading = function (t) {
    return '<div class="agh">' + esc(t) + "</div>";
  };
  $("#ag-monitor").innerHTML =
    (offers.mlpages.length ? cards(offers.mlpages) : '<p class="muted">MLflow is not available in this session.</p>') +
    (offers.files || offers.active ? groupHeading("Portal") + cards(ok([offers.files, offers.active])) : "");
  // Home: who, and four numbers that lead to the pages
  $("#home-title").textContent = "Home";
  var jobs = s.jobs || [],
    running = jobs.filter(function (j) {
      return j.state === "RUNNING";
    }).length,
    queued = jobs.filter(function (j) {
      return j.state === "PENDING";
    }).length;
  var runs = s.runs || [],
    benched = runs.filter(function (r) {
      return r.lm_scores && Object.keys(r.lm_scores).length;
    }).length;
  var dk = s.disk,
    dw = $("#diskwarn");
  if (dk && dk.low) {
    dw.hidden = false;
    dw.textContent =
      "The disk with your run folder (" +
      dk.path +
      ") has only " +
      dk.free_gb +
      " GB free of " +
      dk.total_gb +
      " GB. Checkpoints can be large (about 1 GB for a LoRA run of a 14B model, but around 140 GB for a full fine-tune of it): save them on a disk with more room (New run, Create recipe, Checkpoints, Save them in), or clear old runs and checkpoints.";
  } else {
    dw.hidden = true;
  }
  var energyTotal = null;
  runs.forEach(function (r) {
    if (r.energy_kwh != null) energyTotal = (energyTotal || 0) + r.energy_kwh;
  });
  var tile = function (k, v, sub, attrs) {
    return (
      '<button type="button" class="sumtile" ' +
      attrs +
      '><span class="k">' +
      esc(k) +
      '</span><span class="v">' +
      v +
      '</span><span class="s" title="' +
      esc(sub) +
      '">' +
      esc(sub) +
      "</span></button>"
    );
  };
  var fin = runs.filter(function (r) {
      return r.status === "FINISHED";
    }).length,
    bad = runs.filter(function (r) {
      return r.status === "FAILED" || r.status === "KILLED";
    }).length;
  var nver = 0;
  (regModels || []).forEach(function (m) {
    nver += (m.refs || []).length;
  });
  var jr = jrows(),
    live = jr.filter(function (r) {
      return r.st === "running" || r.st === "queued" || r.st === "serving";
    }),
    failed = jr.filter(function (r) {
      return r.st === "failed" && !r.fixed;
    });
  $("#home-meta").textContent = (s.user ? "Account " + s.user : "") + (s.cluster ? " · " + s.cluster : "");
  // one line of status instead of a wall of tiles
  var gs = JS.gsum,
    gfree = gs ? gs.f : null,
    gall = gs ? gs.g : 0;
  /* At a glance: one line per thing, the number on the right and a way into its page; GPUs and GPU hours carry a thin bar */
  var cr = s.credits,
    row = function (icon, k, sub, v, attrs, bar) {
      return (
        '<button type="button" class="gl" ' +
        attrs +
        '><span class="gi">' +
        ic(icon) +
        '</span><span class="gk">' +
        esc(k) +
        (sub ? "<small>" + esc(sub) + "</small>" : "") +
        '</span><span class="gv">' +
        v +
        "</span>" +
        ic("chevr", "gc") +
        (bar != null
          ? '<span class="gbar"><i style="width:' + Math.max(0, Math.min(100, bar)).toFixed(1) + '%"></i></span>'
          : "") +
        "</button>"
      );
    };
  var nfold = ((pathOpts && pathOpts.model_dirs) || []).length,
    nds = ((pathOpts && pathOpts.datasets) || []).length,
    ntr = (regModels || []).length;
  var fin2 = runs.filter(function (r) {
      return r.status === "FINISHED";
    }).length,
    live2 = runs.filter(function (r) {
      return r.status === "RUNNING";
    }).length;
  $("#sumrow").innerHTML =
    (gfree != null
      ? row(
          "mon",
          "GPUs free",
          gs.p,
          gfree.toLocaleString() + "<small> of " + gall.toLocaleString() + "</small>",
          'data-go="cluster"',
          gall ? (100 * gfree) / gall : 0,
        )
      : "") +
    row(
      "train",
      "Training runs",
      live2 ? live2 + " running · " + fin2 + " finished" : fin2 + " finished",
      String(runs.length),
      'data-go="train" data-scroll="#runsec"',
    ) +
    row(
      "reg",
      "Models",
      ntr + " trained · " + nfold + (nfold === 1 ? " folder" : " folders"),
      String(ntr + nfold),
      'data-go="registry"',
    ) +
    row("data", "Datasets", nds === 1 ? "1 dataset" : nds + " datasets", String(nds), 'data-go="datasets"') +
    (cr && !cr.error && cr.used != null
      ? row(
          "chart",
          "GPU hours used",
          cr.total ? "of " + Math.round(cr.total).toLocaleString("en-US") + " in your allocation" : "this allocation",
          Math.round(+cr.used || 0).toLocaleString("en-US"),
          'data-go="cluster"',
          cr.total ? (100 * (+cr.used || 0)) / cr.total : null,
        )
      : "");
  // recent runs, newest first, a page at a time
  var recent = pageOf(
    "hr",
    runs.slice().sort(function (a, b) {
      return (b.started || 0) - (a.started || 0);
    }),
  );
  $("#home-runs").innerHTML = recent.length
    ? '<ul class="hlist">' +
      recent
        .map(function (r) {
          return (
            '<li data-hrun="' +
            esc(r.run_id) +
            '"><div class="hm"><b>' +
            esc(r.name) +
            "</b><span>" +
            (r.started ? "started " + ago(r.started) : "") +
            (r.eval_loss != null
              ? " · eval loss " + formatNumber(r.eval_loss, 3)
              : r.loss != null
                ? " · loss " + formatNumber(r.loss, 3)
                : "") +
            "</span></div>" +
            runBadge(r) +
            "</li>"
          );
        })
        .join("") +
      "</ul>"
    : '<div class="xempty"><b>No runs yet</b>Use New training job on the Training page to start one.</div>';
  // recently added models and datasets, newest first
  var added = [];
  ((pathOpts && pathOpts.model_dirs) || []).forEach(function (m) {
    added.push({
      t: m.date || 0,
      h:
        '<li data-hgo="mdir" data-p="' +
        esc(m.path) +
        '"><div class="hm"><b><span class="htag m">Model</span>' +
        esc(m.name) +
        "</b><span>" +
        (m.source === "merged"
          ? "Full model" + (m.base ? " from " + esc(m.base) : "")
          : m.source === "folder"
            ? "Added folder"
            : m.source === "upload"
              ? "Uploaded"
              : "Hugging Face · " + esc(m.repo || "")) +
        '</span></div><span class="hr">' +
        (m.date ? ago(m.date) : "") +
        "</span></li>",
    });
  });
  ((pathOpts && pathOpts.datasets) || []).forEach(function (d) {
    var v = d.versions[0];
    added.push({
      t: v.created || 0,
      h:
        '<li data-hgo="data" data-n="' +
        esc(d.name) +
        '" data-v="' +
        esc(v.version) +
        '"><div class="hm"><b><span class="htag d">Dataset</span>' +
        esc(d.name) +
        " v" +
        esc(v.version) +
        "</b><span>" +
        (v.kind === "tokenized" ? "Tokenized" : "Raw") +
        (v.rows != null ? " · " + Number(v.rows).toLocaleString() + " rows" : "") +
        '</span></div><span class="hr">' +
        (v.created ? ago(v.created) : "") +
        "</span></li>",
    });
  });
  added.sort(function (a, b) {
    return b.t - a.t;
  });
  drawHomeCharts();
  $("#home-new").innerHTML = added.length
    ? '<ul class="hlist">' +
      pageOf("ha", added)
        .map(function (x) {
          return x.h;
        })
        .join("") +
      "</ul>"
    : pathOpts
      ? '<div class="xempty"><b>No models or datasets yet</b>Add them on the Models and Datasets pages.</div>'
      : /* still asking: rows of the list's own height, so the card does not grow when they arrive */
        '<ul class="hlist" aria-busy="true">' +
        new Array(6).join('<li class="hph"><div class="hm"><b>&nbsp;</b><span>&nbsp;</span></div></li>') +
        "</ul>";
}
document.addEventListener("click", function (e) {
  var t = e.target,
    li;
  if (!t.closest || !t.closest("#home-new,#home-runs")) return;
  if (t.closest("[data-start]")) return;
  if ((li = t.closest("[data-hrun]"))) {
    go("train");
    runDetails(li.getAttribute("data-hrun"));
    return;
  }
  if ((li = t.closest("[data-hjob]"))) {
    go("home");
    jselect(Number(li.getAttribute("data-hjob")));
    return;
  }
  if ((li = t.closest("[data-hgo]"))) {
    var k = li.getAttribute("data-hgo");
    if (k === "mdir") {
      go("registry");
      modelDetails(li.getAttribute("data-p"));
    } else {
      go("datasets");
      analyseData(li.getAttribute("data-n"), li.getAttribute("data-v"));
    }
  }
});
var MENUS = { docs: "", user: "" };
function closeMenus() {
  closePop();
}
$("#brand").addEventListener("click", function (e) {
  e.preventDefault();
  closeMenus();
  go("home");
});
document.addEventListener("click", function (e) {
  var it = e.target.closest(
    ".mi,.sumtile,.h2row [data-open],.phact [data-open],.ni,.xmi,.hstrip [data-go],.glance [data-go],.hlist [data-go],.hmore [data-go]",
  );
  if (!it || it.classList.contains("off")) return;
  if (it.getAttribute("data-act") === "wd-copy") {
    var wp = it.getAttribute("data-path") || ""; /* the menu stays open; the row says it worked */
    (navigator.clipboard ? navigator.clipboard.writeText(wp) : Promise.reject())
      .then(function () {
        rowCopied(it);
      })
      .catch(function () {
        window.prompt("Copy this:", wp);
      });
    return;
  }
  closeMenus();
  var kind = it.getAttribute("data-open"),
    gp = it.getAttribute("data-go"),
    sc = it.getAttribute("data-scroll"),
    dg = it.getAttribute("data-dialog"),
    act = it.getAttribute("data-act");
  if (act === "logout") {
    askLogout();
    return;
  }
  if (act === "wd-copy" || act === "wd-open") {
    var p = it.getAttribute("data-path") || "",
      text = act === "wd-copy" ? p : "bhaskera-dashboard ray --workdir '" + p.replace(/'/g, "'\\''") + "'";
    var said =
      act === "wd-copy"
        ? "Path copied."
        : "Command copied. Run it in a terminal on the cluster: it opens a second page on that folder, this one keeps running.";
    (navigator.clipboard ? navigator.clipboard.writeText(text) : Promise.reject())
      .then(function () {
        toast(said);
      })
      .catch(function () {
        window.prompt("Copy this:", text);
      });
    return;
  }
  if (act && act.indexOf("dl-") === 0) {
    openDl(act.slice(3));
    return;
  }
  if (act === "data-register") {
    openData();
    return;
  }
  if (act === "model-add") {
    addModelDir();
    return;
  }
  if (act === "up-data" || act === "up-model") {
    openUpload(act === "up-data" ? "data" : "model");
    return;
  }
  if (kind) {
    launchForm.hours = "";
    if (it.getAttribute("data-tool")) launchForm.tl.tool = it.getAttribute("data-tool");
    if (kind === "recipe") {
      var ck = it.getAttribute("data-ckind"),
        mode = it.getAttribute("data-mode"),
        meth = it.getAttribute("data-method");
      if (ck) {
        var cm = ((launchForm.opts && launchForm.opts.model_catalog) || []).filter(function (m) {
          return m.path === launchForm.rc.model;
        })[0];
        launchForm.rc.kind = ck;
        if (cm && cm.kind !== ck) {
          launchForm.rc.model = "";
          launchForm.rc.modelOther = false;
        }
      }
      if (meth) launchForm.rc.method = meth;
      else if (ck && (launchForm.rc.method === "custom" || (ck === "multimodal" && launchForm.rc.method === "qlora")))
        launchForm.rc.method = "";
      launchForm.rc.prepOnly = mode === "raw";
      if (mode) launchForm.rc.dataMode = mode;
      else if (ck) launchForm.rc.dataMode = "";
    }
    launchForm.own.open = it.getAttribute("data-own") === "open";
    openStart(kind, it.getAttribute("data-run"));
    if (launchForm.own.open)
      setTimeout(function () {
        var d = document.querySelector("[data-own='1']");
        if (d) {
          d.scrollIntoView({ block: "center" });
          var n = $("#f-tname");
          if (n) n.focus();
        }
      }, 60);
    return;
  }
  if (dg) {
    $("#" + dg).showModal();
    return;
  }
  if (gp) {
    go(gp, sc);
    return;
  }
  if (sc) {
    var t = document.querySelector(sc);
    if (t && !t.hidden) {
      if (t.tagName === "DETAILS") t.open = true;
      t.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }
});

/* ---- log out ---- */
function askLogout() {
  $("#bye-text").textContent = PROXY
    ? "This signs you out of the portal. Jobs you started keep running, and you can open ExaAI again from the portal."
    : "This stops the dashboard, also for anyone else who has it open from this account. Jobs keep running. To leave without stopping it, close this tab.";
  $("#bye-ok").disabled = false;
  $("#bye").showModal();
}
$("#bye-cancel").addEventListener("click", function () {
  $("#bye").close();
});
$("#bye-ok").addEventListener("click", function () {
  $("#bye-ok").disabled = true;
  api("api/logout", {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Requested-With": "bhaskera" },
    body: "{}",
  })
    .then(function (r) {
      $("#bye").close();
      if (!r.j || !r.j.ok) {
        toast("Could not log out: " + ((r.j && r.j.error) || "the hub did not answer"));
        return;
      }
      if (r.j.mode === "portal") {
        var pl = (state && state.portal) || {};
        location.href = pl.logout || "/logout";
        return;
      }
      var lg = $("#brand svg.xlogo");
      document.body.innerHTML =
        '<main class="byepage"><div class="byebrand">' +
        (lg ? lg.outerHTML : "<b>ExaAI</b>") +
        "</div>" +
        "<h1>You are logged out</h1><p>Your jobs keep running on the cluster.</p>" +
        '<div class="byestep"><span>Run your ssh command again, then reload.</span></div>' +
        '<button type="button" class="btn primary" onclick="location.reload()">Reload</button></main>';
    })
    .catch(function () {
      $("#bye").close();
      toast("The page could not reach the hub.");
    });
});
