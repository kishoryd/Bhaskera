/* Delete and Remove act only after the button is held down for a second: a stray click does nothing but say so. */
var HOLD_SEL =
    "button[data-rm]:not(#chat-files *),[data-rv=remove],[data-dv=remove],[data-dv=delete],[data-md=remove],[data-md=delete],#md-del,button[data-jhide],button[data-restart],button[data-start=resume],button[data-cancel]",
  HOLD_GO = "[data-restart],[data-start=resume]",
  HOLD_MS = 1000;
(function () {
  var cur = null;
  function stop() {
    if (!cur) return;
    clearTimeout(cur.t);
    cur.b.classList.remove("holding");
    cur = null;
  }
  function start(b) {
    stop();
    b.classList.add("holdb");
    if (b.matches(HOLD_GO)) b.classList.add("holdok");
    void b.offsetWidth;
    b.classList.add("holding");
    cur = {
      b: b,
      t: setTimeout(function () {
        var x = cur.b;
        stop();
        x.setAttribute("data-sure", "1");
        x._held = true;
        x.click();
        x._held = false;
        if (x.matches("[data-start=resume]") && x.isConnected) {
          x.classList.add("busy");
          x._label = x.innerHTML;
          x.innerHTML = '<span class="bspin" aria-hidden="true"></span>Opening…';
          var back = function () {
            if (x.isConnected) {
              x.classList.remove("busy");
              x.innerHTML = x._label;
            }
          };
          setTimeout(back, $("#startbox").open ? 300 : 2500);
        }
      }, HOLD_MS),
    };
  }
  document.addEventListener(
    "pointerdown",
    function (e) {
      if (e.button) return;
      var b = e.target.closest && e.target.closest(HOLD_SEL);
      if (b && !b.disabled) start(b);
    },
    true,
  );
  ["pointerup", "pointercancel", "pointerleave", "dragstart"].forEach(function (n) {
    document.addEventListener(
      n,
      function (e) {
        if (cur && (n !== "pointerleave" || e.target === cur.b)) stop();
      },
      true,
    );
  });
  document.addEventListener(
    "keydown",
    function (e) {
      if ((e.key === "Enter" || e.key === " ") && !e.repeat) {
        var b = e.target.closest && e.target.closest(HOLD_SEL);
        if (b) {
          e.preventDefault();
          start(b);
        }
      }
    },
    true,
  );
  document.addEventListener(
    "keyup",
    function (e) {
      if (e.key === "Enter" || e.key === " ") stop();
    },
    true,
  );
  document.addEventListener(
    "click",
    function (e) {
      var b = e.target.closest && e.target.closest(HOLD_SEL);
      if (!b || b._held) return;
      e.stopImmediatePropagation();
      e.preventDefault();
      toast("Hold the button down to " + (b.textContent.trim().toLowerCase() || "confirm") + ".");
    },
    true,
  );
  document.addEventListener("mouseover", function (e) {
    var b = e.target.closest && e.target.closest(HOLD_SEL);
    if (b && !b.hasAttribute("data-holdt")) {
      b.setAttribute("data-holdt", "1");
      b.title = (b.title ? b.title + " " : "") + "Hold to confirm.";
    }
  });
})();
(function () {
  var c = document.getElementById("home-charts"),
    g = document.getElementById("home-vis");
  if (!c || !g) return;
  var off = false;
  try {
    off = localStorage.getItem("exaai.homeCharts") === "off";
  } catch (e) {}
  function apply() {
    g.hidden = !c.checked;
    try {
      localStorage.setItem("exaai.homeCharts", c.checked ? "on" : "off");
    } catch (e) {}
    if (c.checked) window.dispatchEvent(new Event("resize"));
  }
  c.checked = !off;
  apply();
  c.addEventListener("change", apply);
})();
function jselect(id, keepTab) {
  if (!keepTab) JS.ptab = "Summary";
  JS.sel = id;
  markSel();
  drawPanel(false);
}

/* menus: New job, row actions, kinds, account, help */
var popFor = null;
/* Menus open when the mouse rests on their button, and close soon after it leaves both the button and the menu. A click
   still opens and closes them (and is the only way on touch screens and from the keyboard). */
var HOVER_MENU = "[data-menu],#b-new,#b-kind,#bellbtn,#helpbtn,#who";
(function () {
  var openT = 0,
    closeT = 0;
  function mouse(e) {
    if (e.pointerType !== "mouse") return false;
    try {
      return localStorage.getItem("exaai.hoverMenus") !== "off";
    } catch (x) {
      return true;
    }
  }
  document.addEventListener("pointerover", function (e) {
    if (!mouse(e)) return;
    var b = e.target.closest && e.target.closest(HOVER_MENU),
      inPop = e.target.closest && e.target.closest("#pop");
    if (b || inPop) clearTimeout(closeT);
    if (b && popFor !== b) {
      clearTimeout(openT);
      openT = setTimeout(function () {
        if (b.matches(":hover") && popFor !== b) {
          b._hov = Date.now();
          b.click();
        }
      }, 120);
    }
  });
  document.addEventListener("pointerout", function (e) {
    if (!mouse(e)) return;
    var from = e.target.closest && (e.target.closest(HOVER_MENU) || e.target.closest("#pop")),
      to =
        e.relatedTarget &&
        e.relatedTarget.closest &&
        (e.relatedTarget.closest(HOVER_MENU) || e.relatedTarget.closest("#pop"));
    if (from && !to) {
      clearTimeout(openT);
      if (popFor && popFor.matches(HOVER_MENU)) {
        clearTimeout(closeT);
        closeT = setTimeout(function () {
          if (
            popFor &&
            popFor.matches(HOVER_MENU) &&
            !popFor.matches(":hover") &&
            !$("#pop").matches(":hover") &&
            !window.BELL_SWIPE
          )
            closePop();
        }, 300);
      }
    }
  });
  document.addEventListener(
    "click",
    function (e) {
      var b = e.target.closest && e.target.closest(HOVER_MENU); // a click just after the hover opened it keeps it open
      if (b && popFor === b && b._hov && e.isTrusted && Date.now() - b._hov < 1500) {
        e.stopImmediatePropagation();
      }
    },
    true,
  );
})();
function openPop(btn, html, cls) {
  var p = $("#pop");
  p.className = "pop " + (cls || "");
  p.innerHTML = html;
  var r = btn.getBoundingClientRect();
  var w = p.offsetWidth,
    h = p.offsetHeight,
    x = Math.min(r.right - w, innerWidth - w - 8);
  if (x < 8) x = 8;
  var y = r.bottom;
  if (y + h > innerHeight - 8) y = Math.max(8, r.top - h);
  p.style.left = x + "px";
  p.style.top = y + "px";
  if (popFor) popFor.setAttribute("aria-expanded", "false");
  popFor = btn;
  btn.setAttribute("aria-expanded", "true");
  requestAnimationFrame(function () {
    p.classList.add("on");
    var f = p.querySelector("button:not([disabled]),input,a");
    if (f && !(btn._hov && Date.now() - btn._hov < 400)) f.focus({ preventScroll: true });
  });
}
function closePop() {
  clearTimeout(closePop.t);
  $("#pop").classList.remove("on");
  if (popFor) {
    popFor.setAttribute("aria-expanded", "false");
    popFor = null;
  }
}
/* A menu stays while the pointer is over it or its button, and closes shortly after the pointer leaves both. */
document.addEventListener("mouseover", function (e) {
  if (!popFor || $("#pop").classList.contains("pask")) return; // a question stays until it is answered
  var inside = e.target.closest && (e.target.closest("#pop") || e.target.closest("[aria-expanded=true]") === popFor);
  clearTimeout(closePop.t);
  if (!inside) closePop.t = setTimeout(closePop, 350);
});
function popItem(o) {
  var inner =
    (o.ic && MENU_ICONS[o.ic] ? '<span class="pic">' + MENU_ICONS[o.ic] + "</span>" : "") +
    "<span>" +
    esc(o.t) +
    (o.d ? '<span class="d">' + esc(o.d) + "</span>" : "") +
    "</span>" +
    (o.tag ? '<span class="tag">' + esc(o.tag) + "</span>" : "");
  if (o.href && !o.off)
    return (
      '<a class="two xmi" role="menuitem" href="' +
      esc(o.href) +
      '"' +
      (o.href.charAt(0) === "#" ? "" : ' target="_blank" rel="noopener"') +
      ">" +
      inner +
      "</a>"
    );
  return (
    '<button type="button" class="two xmi' +
    (o.off ? " off" : "") +
    '" role="menuitem" ' +
    (o.attrs || "") +
    (o.off ? " disabled" : "") +
    ">" +
    inner +
    "</button>"
  );
}
function popGroup(title, items) {
  items = items.filter(Boolean);
  return items.length ? (title ? '<div class="pmh">' + esc(title) + "</div>" : "") + items.map(popItem).join("") : "";
}
var DL = {
    data: {
      ic: "data",
      t: "From Hugging Face",
      d: "Download a dataset and keep it as a version",
      attrs: 'data-act="dl-dataset"',
    },
    model: {
      ic: "box",
      t: "Download from Hugging Face",
      d: "A base model, into a folder you choose",
      attrs: 'data-act="dl-model"',
    },
    updata: {
      ic: "up",
      t: "Upload from your computer",
      d: "Data files from this computer, kept as a version",
      attrs: 'data-act="up-data"',
    },
    upmodel: {
      ic: "up",
      t: "Upload from your computer",
      d: "A model folder from this computer",
      attrs: 'data-act="up-model"',
    },
  },
  DEPLOY = { ic: "chat", t: "Start inference", d: "Serve a model for chat and testing", attrs: 'data-open="serve"' };
function planned(t, d) {
  return { ic: "play", t: t, d: d, tag: "Planned", off: true };
} /* on the roadmap: shown, not yet usable */
var PLANNED = {
  synth: planned("Synthetic data", "Generate training examples with a larger model"),
  cpt: planned("Continued pretraining", "Keep pretraining a base model on new text"),
  distil: planned("Distillation", "Train a small model from a large one"),
  pref: planned("Preference tuning", "DPO on chosen and rejected answers"),
  agent: planned("Agent evaluation", "Run a model on tool-use tasks and keep the traces"),
};
function pageMenu(name) {
  var o = offer(),
    P = PLANNED;
  return (
    {
      "data-add": popGroup("", [DL.updata, DL.data, o.dataadd]),
      "data-process": popGroup("", [o.clean, o.split, o.prep]),
      "train-new": popGroup("Fine-tune", [o.text, o.image]) + "<hr>" + popGroup("", [o.train, o.sweep]),
      "train-more": popGroup("", [o.resume, o.recommend]),
      "eval-new": popGroup("", [o.bench, o.judge]),
      "eval-more": popGroup("", [o.owntest]),
      "model-add": popGroup("", [DL.upmodel, DL.model, o.modeladd]),
      "model-more": popGroup("", [o.register, o.export]),
    }[name] || ""
  );
}
function newJobMenu() {
  var o = offer(),
    P = PLANNED;
  return [
    popGroup("Data", [o.clean, o.split, o.prep]),
    popGroup("Training", [o.text, o.image, o.train, o.sweep, o.resume]),
    popGroup("Evaluation", [o.bench, o.judge]),
    popGroup("Inference", [DEPLOY, o.export]),
  ].join("<hr>");
}
function rowPop(r) {
  /* MLflow and the log are in the side panel: the menu keeps the rest */
  var L = jlinks(r),
    live = /running|serving|queued/.test(r.st),
    groups = [];
  var open =
    (L.ray ? '<a role="menuitem" href="' + esc(L.ray) + '" target="_blank" rel="noopener">Ray Dashboard</a>' : "") +
    (r.st === "serving" && r.j.share
      ? '<button type="button" role="menuitem" data-toaccess="1">API access</button>'
      : r.st === "serving" && r.j.serve && r.j.serve.ready
        ? '<button type="button" role="menuitem" data-chat="' + r.id + '">Open chat</button>'
        : "");
  if (open) groups.push(open);
  if (live)
    groups.push(
      '<button type="button" role="menuitem" class="danger" data-jopen="' +
        r.id +
        '" data-jcancel="1">' +
        (r.st === "serving" ? "Stop endpoint…" : "Cancel job…") +
        "</button>",
    );
  else {
    if (
      /failed|cancelled|completed/.test(r.st) &&
      (r.k === "serve" || r.k === "eval" || (r.k === "train" && r.st === "completed"))
    )
      groups.push('<button type="button" role="menuitem" data-jopen="' + r.id + '">Restart…</button>');
    if ((r.st === "failed" || r.st === "cancelled") && r.k === "train")
      groups.push(
        (canResume(r)
          ? '<button type="button" role="menuitem" data-start="resume" data-run="' +
            esc(r.run.run_id) +
            '">Resume</button>'
          : "") +
          '<button type="button" role="menuitem" data-jopen="' +
          r.id +
          '">Restart…</button>',
      );
    groups.push(
      '<button type="button" role="menuitem" data-jhide="' +
        r.id +
        '" title="Take it off this list. Its log, files and MLflow run stay.">Remove</button>',
    );
  }
  return groups.join("<hr>");
}
function kindPop() {
  var present = {};
  jrows().forEach(function (r) {
    present[r.kind] = 1;
  });
  var ks = Object.keys(JKIND)
    .map(function (k) {
      return JKIND[k];
    })
    .filter(function (k) {
      return present[k] || JS.kinds.indexOf(k) >= 0;
    });
  return (
    '<div class="pmh">Show these kinds</div>' +
    (ks.length
      ? ks
          .map(function (k) {
            return (
              '<label><input type="checkbox" data-k="' +
              esc(k) +
              '"' +
              (JS.kinds.indexOf(k) >= 0 ? " checked" : "") +
              ">" +
              esc(k) +
              "</label>"
            );
          })
          .join("")
      : '<div class="pmh">No jobs yet</div>') +
    '<hr><button type="button" data-kclear>Show all kinds</button>'
  );
}
function kindLabel() {
  $("#kind-l").textContent = JS.kinds.length
    ? JS.kinds.length + (JS.kinds.length > 1 ? " kinds" : " kind")
    : "All kinds";
}
function copyText(t, said, btn) {
  (navigator.clipboard ? navigator.clipboard.writeText(t) : Promise.reject())
    .then(function () {
      btn ? copiedTick(btn) : toast(said);
    })
    .catch(function () {
      window.prompt("Copy this:", t);
    });
}
/* A copy button says it worked with a tick in place, not a toast. */
var SPARK = '<span class="spk" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i><i></i></span>';
function rowCopied(row) {
  var a = row.querySelector(".acp");
  if (!a) return;
  if (a._t) clearTimeout(a._t);
  else a._h = a.innerHTML;
  a.innerHTML = '<span class="tkw">' + ic("check") + SPARK + '</span><span class="acl">Copied</span>';
  a.classList.add("done");
  row.setAttribute("aria-label", "Path copied");
  a._t = setTimeout(function () {
    a.innerHTML = a._h;
    a.classList.remove("done");
    row.removeAttribute("aria-label");
    a._t = 0;
  }, 1600);
}
/* A finished action on a main button: the button turns green and draws a circle with a tick, no message. */
function doneTick(btn, said) {
  var html = btn.innerHTML;
  btn.style.minWidth = btn.offsetWidth + "px";
  btn.classList.add("okdone");
  btn.setAttribute("aria-label", said || "Done");
  btn.innerHTML =
    '<svg class="tcheck" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="10"/><path d="M7.2 12.4l3.2 3.2 6.4-6.6"/></svg>';
  setTimeout(function () {
    btn.innerHTML = html;
    btn.classList.remove("okdone");
    btn.removeAttribute("aria-label");
    btn.style.minWidth = "";
  }, 1600);
}
function copiedTick(btn, said) {
  if (btn._tick) clearTimeout(btn._tick);
  else {
    btn._html = btn.innerHTML;
    btn.style.minWidth = btn.offsetWidth + "px";
  }
  btn.innerHTML = '<span class="tkw">' + ic("check") + SPARK + "</span>";
  btn.classList.add("copied");
  btn.setAttribute("aria-label", said || "Copied");
  btn._tick = setTimeout(function () {
    btn.innerHTML = btn._html;
    btn.classList.remove("copied");
    btn.removeAttribute("aria-label");
    btn.style.minWidth = "";
    btn._tick = 0;
  }, 1500);
}
function batchCancel() {
  var ids = Object.keys(JS.checked)
      .filter(function (k) {
        return JS.checked[k];
      })
      .map(Number),
    live = jrows().filter(function (r) {
      return ids.indexOf(r.id) >= 0 && /running|serving|queued/.test(r.st);
    });
  if (!live.length) {
    toast("None of the selected jobs is still running or queued.");
    return;
  }
  if (!(JS.batchArmed && Date.now() < JS.batchArmed)) {
    JS.batchArmed = Date.now() + 5000;
    syncChecks();
    setTimeout(function () {
      if (JS.batchArmed && Date.now() >= JS.batchArmed) {
        JS.batchArmed = 0;
        syncChecks();
      }
    }, 5200);
    return;
  }
  JS.batchArmed = 0;
  Promise.all(
    live.map(function (r) {
      return api("api/launch", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Requested-With": "bhaskera" },
        body: JSON.stringify({ action: "start", kind: "cancel", job: String(r.id) }),
      })
        .then(function (x) {
          return x.j && x.j.ok;
        })
        .catch(function () {
          return false;
        });
    }),
  ).then(function (ok) {
    var n = ok.filter(Boolean).length;
    toast(
      n +
        " of " +
        live.length +
        (live.length === 1 ? " job" : " jobs") +
        " cancelled." +
        (n < live.length ? " Open a job that is still listed to see why." : ""),
    );
    JS.checked = {};
    refresh();
  });
}
/* The question before jobs leave the list, next to the button that was pressed. */
var asked = [];
function askHide(btn, ids) {
  var r = ids.length === 1 && jrow(Number(ids[0]));
  asked = ids;
  openPop(
    btn,
    '<p class="pask-t"><b>' +
      (ids.length === 1
        ? "Remove job " + esc(ids[0]) + " from the list?"
        : "Remove " + ids.length + " jobs from the list?") +
      "</b>" +
      (r ? "<span>" + esc(r.name) + "</span>" : "") +
      (ids.length === 1 ? "Its log, files and MLflow run stay." : "Their logs, files and MLflow runs stay.") +
      '</p><div class="pask-b"><button type="button" data-jno>Keep</button><button type="button" class="yes" data-jyes>Remove</button></div>',
    "pask",
  );
}
function hideJobs(ids) {
  postLaunch({ kind: "jobs", action: "remove", ids: ids })
    .then(function (r) {
      if (r.j && r.j.ok) {
        ids.forEach(function (i) {
          delete JS.checked[i];
        });
        if (JS.sel != null && ids.indexOf(String(JS.sel)) >= 0) jselect(null);
        toast(ids.length === 1 ? "Removed from the list." : ids.length + " jobs removed from the list.");
        refresh();
      } else toast((r.j && r.j.error) || "Could not remove that.");
    })
    .catch(function () {
      toast("The page could not reach the hub.");
    });
}
function batchHide(btn) {
  var ids = Object.keys(JS.checked)
      .filter(function (k) {
        return JS.checked[k];
      })
      .map(Number),
    ended = jrows().filter(function (r) {
      return ids.indexOf(r.id) >= 0 && !/running|serving|queued/.test(r.st);
    });
  if (!ended.length) {
    toast("Only jobs that have ended can be removed from the list.");
    return;
  }
  askHide(
    btn,
    ended.map(function (r) {
      return String(r.id);
    }),
  );
}
function batchLogs() {
  var ids = Object.keys(JS.checked).filter(function (k) {
    return JS.checked[k];
  });
  toast("Collecting " + ids.length + (ids.length === 1 ? " log" : " logs") + " …", { busy: true });
  Promise.all(
    ids.map(function (id) {
      return fetch("api/log?job=" + id + "&lines=1000", { cache: "no-store" })
        .then(function (r) {
          return r.json();
        })
        .then(function (d) {
          return (
            "===== job " + id + (d.path ? " · " + d.path : "") + " =====\n" + (d.error || (d.lines || []).join("\n"))
          );
        })
        .catch(function () {
          return "===== job " + id + " =====\nThe log could not be loaded.";
        });
    }),
  ).then(function (parts) {
    var a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([parts.join("\n\n") + "\n"], { type: "text/plain" }));
    a.download = "exaai-logs-" + ids.join("-").slice(0, 60) + ".txt";
    document.body.appendChild(a);
    a.click();
    setTimeout(function () {
      URL.revokeObjectURL(a.href);
      a.remove();
    }, 1000);
    toast("Logs saved as one text file (the last 1,000 lines of each).");
  });
}

document.addEventListener("click", function (e) {
  var b = e.target.closest && e.target.closest("#panel [data-jhide]");
  if (!b) return;
  hideJobs([b.getAttribute("data-jhide")]);
});
document.addEventListener("click", function (e) {
  var t = e.target,
    b;
  if (t.closest("#pop")) {
    if (t.closest("[data-jno],[data-jyes]")) {
      closePop();
      if (t.closest("[data-jyes]")) hideJobs(asked);
      return;
    }
    if ((b = t.closest("[data-jopen]"))) {
      closePop();
      go("home");
      jselect(Number(b.getAttribute("data-jopen")));
      if (b.getAttribute("data-jcancel"))
        setTimeout(function () {
          var c = $("#panel [data-cancel]");
          if (c) c.focus();
        }, 300);
      return;
    }
    if ((b = t.closest("[data-jhide]"))) {
      closePop();
      hideJobs([b.getAttribute("data-jhide")]);
      return;
    }
    if ((b = t.closest("[data-jcopy]"))) {
      closePop();
      copyText(b.getAttribute("data-jcopy"), "Job ID copied.");
      return;
    }
    var kc = t.closest("input[data-k]");
    if (kc) {
      var k = kc.getAttribute("data-k"),
        i = JS.kinds.indexOf(k);
      if (kc.checked && i < 0) JS.kinds.push(k);
      if (!kc.checked && i >= 0) JS.kinds.splice(i, 1);
      kindLabel();
      JS.page = 0;
      drawJobs(true);
      return;
    }
    if (t.closest("[data-kclear]")) {
      JS.kinds = [];
      kindLabel();
      drawJobs(true);
      closePop();
      return;
    }
    if (t.closest("a[role=menuitem],button[role=menuitem]") && !t.closest(".off") && !t.closest("[data-act=wd-copy]"))
      setTimeout(closePop, 0);
    return;
  }
  if (popFor && !t.closest("[aria-haspopup]") && !t.closest("#pop [data-act=wd-copy]") && !window.KEEP_POP) closePop();
  if ((b = t.closest("#b-new"))) {
    popFor === b ? closePop() : openPop(b, newJobMenu(), "pwide");
    return;
  }
  if ((b = t.closest("[data-menu]"))) {
    popFor === b ? closePop() : openPop(b, pageMenu(b.getAttribute("data-menu")), "pwide");
    return;
  }
  if ((b = t.closest("#b-kind"))) {
    popFor === b ? closePop() : openPop(b, kindPop());
    return;
  }
  if ((b = t.closest("#helpbtn"))) {
    popFor === b ? closePop() : openPop(b, MENUS.docs, "pwide");
    return;
  }
  if ((b = t.closest("#who"))) {
    popFor === b ? closePop() : openPop(b, MENUS.user, "pwide");
    return;
  }
  if ((b = t.closest(".ovb"))) {
    var r = jrow(Number(b.getAttribute("data-ov")));
    if (r) {
      popFor === b ? closePop() : openPop(b, rowPop(r));
    }
    return;
  }
  if ((b = t.closest("#bellbtn"))) {
    popFor === b ? closePop() : openPop(b, bellMenu(), "pwide");
    return;
  }
  if ((b = t.closest("input[data-c]"))) {
    JS.checked[b.getAttribute("data-c")] = b.checked;
    syncChecks();
    return;
  }
  if (t.closest("#cball")) {
    var on = t.checked;
    jvisible().forEach(function (x) {
      JS.checked[x.id] = on;
    });
    document.querySelectorAll("input[data-c]").forEach(function (c) {
      c.checked = on;
    });
    syncChecks();
    return;
  }
  if (t.closest("td.cb")) return;
  if ((b = t.closest("#rows [data-jcp]"))) {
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
  if ((b = t.closest("#rows [data-jdel]"))) {
    popFor === b ? closePop() : askHide(b, [b.getAttribute("data-jdel")]);
    return;
  }
  if ((b = t.closest("#rows tr[data-id]")) && !t.closest("a,button")) {
    var id = Number(b.getAttribute("data-id"));
    jselect(JS.sel === id ? null : id);
    return;
  }
  if ((b = t.closest("#stabs button"))) {
    setTab(b.getAttribute("data-t"));
    return;
  }
  if ((b = t.closest("[data-tab]"))) {
    e.preventDefault();
    go("home");
    setTab(b.getAttribute("data-tab"));
    var dt = $("#jobs .dt");
    if (dt) dt.scrollIntoView({ behavior: "smooth", block: "start" });
    return;
  }
  if ((b = t.closest("#jobs th.sortable"))) {
    var k2 = b.getAttribute("data-k");
    JS.sort = JS.sort.k === k2 ? { k: k2, dir: -JS.sort.dir } : { k: k2, dir: k2 === "name" || k2 === "kind" ? 1 : -1 };
    drawJobs(true);
    return;
  }
  if (t.closest("#pgprev")) {
    JS.page = Math.max(0, JS.page - 1);
    drawJobs(true);
    return;
  }
  if (t.closest("#pgnext")) {
    JS.page++;
    drawJobs(true);
    return;
  }
  if (t.closest("#pclose")) {
    jselect(null);
    return;
  }
  if ((b = t.closest("#panel .ptabs button"))) {
    switchPanelTab(b.getAttribute("data-p"));
    return;
  }
  if (t.closest("#logcopy")) {
    copyText((JS.logLines || []).join("\n"), "Log copied.", t.closest("#logcopy"));
    return;
  }
  if ((b = t.closest("#fnote-v"))) {
    jselect(Number(b.getAttribute("data-jopen")));
    return;
  }
  if ((b = t.closest("#fnote-x"))) {
    JS.dismissed = b.getAttribute("data-id");
    try {
      sessionStorage.setItem("exaai-note-dismissed", JS.dismissed);
    } catch (_) {}
    $("#fnote").classList.add("gone");
    return;
  }
  if (t.closest("#b-bcancel")) {
    batchCancel();
    return;
  }
  if (t.closest("#b-bhide")) {
    batchHide(t.closest("#b-bhide"));
    return;
  }
  if (t.closest("#b-blogs")) {
    batchLogs();
    return;
  }
  if (t.closest("#b-bclear")) {
    JS.checked = {};
    document.querySelectorAll("input[data-c]").forEach(function (c) {
      c.checked = false;
    });
    syncChecks();
    return;
  }
  if ((b = t.closest(".ngh"))) {
    var g = b.parentNode;
    g.classList.toggle("closed");
    b.setAttribute("aria-expanded", !g.classList.contains("closed"));
    saveNav();
    return;
  }
  if (t.closest("#navbtn")) {
    var o = document.body.classList.toggle("nav");
    $("#navbtn").setAttribute("aria-expanded", o);
    return;
  }
  if (t.closest("#scrim") || t.closest("#sidenav .ni")) {
    document.body.classList.remove("nav");
  }
});
document.addEventListener("change", function (e) {
  if (e.target.id === "loglevel") paintLog();
  if (e.target.id === "logfollow") {
    JS.logFollow = e.target.checked;
    if (e.target.checked) paintLog();
  }
});
$("#jq").addEventListener("input", function (e) {
  JS.q = e.target.value;
  JS.page = 0;
  drawJobs(true);
});
