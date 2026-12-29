/* ---- page ---- */
function render() {
  var s = state;
  if (!s) return;
  GPN = s.gpus_per_node || null;
  $("#avatar").textContent = (s.user || "?").charAt(0).toUpperCase();
  $("#who").setAttribute("aria-label", "Account " + (s.user || ""));
  setTitle();
  renderMenus();
  renderJobsPage();
  renderRuns();
  renderCompare();
  renderModels();
  renderDataJobs();
  renderSide();
  renderChat();
  if ($("#foot"))
    $("#foot").innerHTML =
      "ExaAI " +
      esc(s.version || "") +
      ', built on Bhaskera · <a href="' +
      esc(safe(s.docs_url) || "#") +
      '" target="_blank" rel="noopener">documentation</a> · <a href="' +
      GITHUB +
      '" target="_blank" rel="noopener">source</a> · \u00a9 2026 C-DAC' +
      (s.workdir ? ' · run folder <span class="mono">' + esc(s.workdir) + "</span>" : "");
}
function clock() {
  var dot = $("#dot"),
    el = $("#updated");
  if (!lastOk || !dot || !el) {
    return;
  }
  var age = Math.round((Date.now() - lastOk) / 1000);
  dot.classList.toggle("stale", age > 30);
  el.title = age > 30 ? "The page lost its connection and is retrying." : "";
  el.textContent = age > 30 ? "reconnecting …" : age < 3 ? "live" : "updated " + age + " s ago";
}
var seenJobs = null;
/* A job that has left the queue may have made something the forms offer (prepared data, checkpoints, a trained run): fetch the
   form options again at once, so the new data is in the suggestions without reopening the page. */
/* A desktop notification when one of your jobs ends, if the browser allows it. The page asks once, on your first click. */
function notifyEnd(id, name, s, late) {
  if (!("Notification" in window) || Notification.permission !== "granted") return;
  try {
    if (localStorage.getItem("exaai.notify") === "off") return;
  } catch (x) {}
  var e = ((s && s.ended) || []).find(function (j) {
      return String(j.id) === String(id);
    }),
    st = e ? e.state : "";
  if (!e && !late) {
    setTimeout(function () {
      notifyEnd(id, name, state, true);
    }, 35000);
    return;
  } /* Slurm's history lags the queue by up to half a minute */
  var how =
    st === "COMPLETED"
      ? "finished"
      : st === "FAILED" || st === "NODE_FAIL" || st === "OUT_OF_MEMORY"
        ? "failed"
        : st === "TIMEOUT"
          ? "hit its time limit"
          : st.indexOf("CANCEL") === 0
            ? "was cancelled"
            : "ended";
  try {
    var n = new Notification("Job #" + id + " " + how, {
      body: (name || "") + (e && e.reason ? "\n" + e.reason : ""),
      tag: "exaai-job-" + id,
    });
    n.onclick = function () {
      window.focus();
      go("home");
      n.close();
    };
  } catch (x) {}
}
document.addEventListener(
  "click",
  function ask() {
    document.removeEventListener("click", ask, true);
    try {
      if (
        "Notification" in window &&
        Notification.permission === "default" &&
        !localStorage.getItem("exaai.notifyAsked")
      ) {
        localStorage.setItem("exaai.notifyAsked", "1");
        Notification.requestPermission();
      }
    } catch (x) {}
  },
  true,
);
function jobsEnded(s) {
  var now = {};
  ((s && s.jobs) || []).forEach(function (j) {
    now[j.id] = j.name || "";
  });
  var gone = seenJobs
      ? Object.keys(seenJobs).filter(function (id) {
          return !(id in now);
        })
      : [],
    prev = seenJobs;
  seenJobs = now;
  if (!gone.length) return;
  gone.forEach(function (id) {
    notifyEnd(id, prev[id], s);
  });
  fetch("api/launch?fresh=1", { cache: "no-store", headers: { "X-Requested-With": "bhaskera" } })
    .then(function (r) {
      return r.json();
    })
    .then(function (o) {
      pathOpts = o;
      regModels = o.models || regModels;
      if ($("#startbox").open && launchForm.opts) {
        launchForm.opts = o;
        if (launchForm.kind === "recipe") renderStart();
      }
      renderMenus();
      renderData();
      gone.forEach(function (id) {
        dataTaskEnded(id, o.datasets);
      });
      gone.forEach(function (id) {
        if (/tokeniz/i.test(prev[id]))
          toast(
            "Tokenizing finished (job #" + id + "). The data is now in the training data list of New training job.",
            { ms: 9000 },
          );
      });
    })
    .catch(function () {});
}
function keep(k, v) {
  try {
    sessionStorage.setItem("exa-" + k, JSON.stringify(v));
  } catch (e) {}
}
function kept(k) {
  try {
    return JSON.parse(sessionStorage.getItem("exa-" + k) || "null");
  } catch (e) {
    return null;
  }
}
function refresh() {
  fetch("api/state", { cache: "no-store" })
    .then(function (r) {
      if (!r.ok) throw new Error(r.status);
      return r.json();
    })
    .then(function (s) {
      state = s;
      lastOk = Date.now();
      render();
      clock();
      jobsEnded(s);
      keep("state", s);
    })
    .catch(function () {
      clock();
    });
}
$("#q").addEventListener("input", function (e) {
  query = e.target.value;
  PG.r = 0;
  if (state) renderRuns();
});
$("#filter").addEventListener("click", function (e) {
  var b = e.target.closest("button");
  if (!b) return;
  filter = b.getAttribute("data-f");
  PG.r = 0;
  Array.prototype.forEach.call(this.querySelectorAll("button"), function (x) {
    x.setAttribute("aria-pressed", x === b ? "true" : "false");
    x.classList.toggle("on", x === b);
  });
  if (state) renderRuns();
});
