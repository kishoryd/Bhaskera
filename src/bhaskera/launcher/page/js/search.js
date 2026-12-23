/* the search at the top: jobs, training runs, models and datasets in one list; picking one opens it */
var GS = { hits: [], i: 0 };
function gsFind(q) {
  q = q.trim().toLowerCase();
  if (!q) return [];
  var has = function () {
      return Array.prototype.join.call(arguments, " ").toLowerCase().indexOf(q) >= 0;
    },
    out = [];
  jrows()
    .filter(function (r) {
      return has(r.name, r.id, r.kind, r.part);
    })
    .slice(0, 6)
    .forEach(function (r) {
      out.push({
        g: "Jobs",
        t: r.name,
        d: r.kind + " · #" + r.id + " · " + (JSTATE[r.st] ? JSTATE[r.st].t : r.st),
        go: function () {
          go("home");
          jselect(r.id);
        },
      });
    });
  ((state && state.runs) || [])
    .filter(function (r) {
      return has(r.name, r.job, r.group, r.run_id);
    })
    .slice(0, 6)
    .forEach(function (r) {
      out.push({
        g: "Training runs",
        t: r.name,
        d:
          (r.job ? "#" + r.job + " · " : "") +
          String(r.status || "").toLowerCase() +
          (r.started ? " · " + ago(r.started) : ""),
        go: function () {
          go("train");
          runDetails(r.run_id);
        },
      });
    });
  (regModels || []).forEach(function (m) {
    (m.refs || []).forEach(function (v) {
      if (
        out.filter(function (x) {
          return x.g === "Models";
        }).length < 6 &&
        has(m.name, v.run_name, v.base_model, (v.aliases || []).join(" "))
      )
        out.push({
          g: "Models",
          t: m.name + " v" + v.version,
          d: "Trained" + (v.run_name ? " · from " + v.run_name : ""),
          go: function () {
            go("registry");
            analyseModel(m.name, v.version);
          },
        });
    });
  });
  ((pathOpts && pathOpts.model_dirs) || []).forEach(function (m) {
    if (
      out.filter(function (x) {
        return x.g === "Models";
      }).length < 8 &&
      has(m.name, m.folder, m.repo, m.base)
    )
      out.push({
        g: "Models",
        t: m.name,
        d:
          m.source === "merged"
            ? "Full model"
            : m.source === "folder"
              ? "Added folder"
              : m.source === "upload"
                ? "Uploaded"
                : "Hugging Face",
        go: function () {
          go("registry");
          modelDetails(m.path);
        },
      });
  });
  ((pathOpts && pathOpts.datasets) || [])
    .filter(function (d) {
      return has(
        d.name,
        d.versions
          .map(function (v) {
            return (v.label || "") + " " + ((v.source && v.source.repo) || "");
          })
          .join(" "),
      );
    })
    .slice(0, 6)
    .forEach(function (d) {
      var v = d.versions[0];
      out.push({
        g: "Datasets",
        t: d.name,
        d:
          "v" +
          v.version +
          " · " +
          (v.kind === "tokenized" ? "tokenised" : "raw") +
          (v.rows != null ? " · " + Number(v.rows).toLocaleString() + " rows" : ""),
        go: function () {
          go("datasets");
          analyseData(d.name, v.version);
        },
      });
    });
  return out;
}
function gsShow() {
  var inp = $("#gsearch"),
    box = $("#gres"),
    q = inp.value;
  GS.hits = gsFind(q);
  GS.i = 0;
  if (!q.trim()) {
    gsHide();
    return;
  }
  var g = null,
    h = "";
  GS.hits.forEach(function (x, i) {
    if (x.g !== g) {
      g = x.g;
      h += '<div class="gh">' + esc(g) + "</div>";
    }
    h +=
      '<button type="button" role="option" data-gi="' +
      i +
      '" class="' +
      (i === 0 ? "on" : "") +
      '"><b>' +
      esc(x.t) +
      "</b><span>" +
      esc(x.d) +
      "</span></button>";
  });
  box.innerHTML = h || '<div class="gnone">Nothing found for “' + esc(q.trim()) + "”</div>";
  var r = inp.closest(".search").getBoundingClientRect();
  box.style.left = r.left + "px";
  box.style.top = r.bottom + 4 + "px";
  box.style.width = r.width + "px";
  box.hidden = false;
  inp.setAttribute("aria-expanded", "true");
}
function gsHide() {
  $("#gres").hidden = true;
  $("#gsearch").setAttribute("aria-expanded", "false");
}
function gsPick(i) {
  var x = GS.hits[i];
  if (!x) return;
  gsHide();
  $("#gsearch").blur();
  x.go();
}
$("#gsearch").addEventListener("input", gsShow);
$("#gsearch").addEventListener("focus", function () {
  if (this.value.trim()) gsShow();
});
$("#gsearch").addEventListener("keydown", function (e) {
  if (e.key === "Enter") {
    e.preventDefault();
    gsPick(GS.i);
    return;
  }
  if (e.key === "Escape") {
    gsHide();
    this.blur();
    return;
  }
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    e.preventDefault();
    if (!GS.hits.length) return;
    GS.i = (GS.i + (e.key === "ArrowDown" ? 1 : -1) + GS.hits.length) % GS.hits.length;
    document.querySelectorAll("#gres button").forEach(function (b) {
      var on = Number(b.getAttribute("data-gi")) === GS.i;
      b.classList.toggle("on", on);
      if (on) b.scrollIntoView({ block: "nearest" });
    });
  }
});
$("#gres").addEventListener("mousedown", function (e) {
  var b = e.target.closest("[data-gi]");
  if (b) {
    e.preventDefault();
    gsPick(Number(b.getAttribute("data-gi")));
  }
});
document.addEventListener("mousedown", function (e) {
  if (!e.target.closest("#gres,.search")) gsHide();
});
addEventListener("resize", gsHide);
document.addEventListener("keydown", function (e) {
  var tag = (e.target.tagName || "").toLowerCase(),
    typing = tag === "input" || tag === "select" || tag === "textarea" || e.target.isContentEditable;
  if (document.querySelector("dialog[open]")) return;
  if (e.key === "Escape") {
    if (popFor) {
      var pf = popFor;
      closePop();
      pf.focus();
      return;
    }
    if (document.body.classList.contains("nav")) {
      document.body.classList.remove("nav");
      return;
    }
    if (JS.sel != null && routeName() === "home") jselect(null);
    return;
  }
  if (e.key === "/" && !typing) {
    e.preventDefault();
    $("#gsearch").focus();
    return;
  }
  if (typing || routeName() !== "home") return;
  if (/^(ArrowDown|ArrowUp|j|k)$/.test(e.key)) {
    var r = jvisible(),
      i = r
        .map(function (x) {
          return x.id;
        })
        .indexOf(JS.sel),
      n = /ArrowDown|j/.test(e.key) ? i + 1 : i - 1;
    if (n >= 0 && n < r.length) {
      e.preventDefault();
      JS.page = Math.floor(n / pgSize("j"));
      drawJobs(false);
      jselect(r[n].id, true);
      var tr = $('#rows tr[data-id="' + r[n].id + '"]');
      if (tr) tr.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
  }
});
addEventListener("resize", function () {
  cink($("#stabs"));
  cink($("#panel .ptabs"));
  closePop();
});
