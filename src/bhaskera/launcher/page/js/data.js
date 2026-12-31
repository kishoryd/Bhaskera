/* ---- data versions, downloads and Hugging Face access ---- */
function postLaunch(body) {
  return api("api/launch", {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Requested-With": "bhaskera" },
    body: JSON.stringify(body),
  });
}
function formatBytes(n) {
  if (n == null) return "–";
  return n >= 2 ** 30
    ? (n / 2 ** 30).toFixed(n >= 10 * 2 ** 30 ? 0 : 1) + " GB"
    : n >= 2 ** 20
      ? (n / 2 ** 20).toFixed(0) + " MB"
      : n >= 1024
        ? (n / 1024).toFixed(0) + " KB"
        : n + " B";
}
var TASK = { state: "idle" },
  TASKS = [],
  taskTimer = null;
function live(t) {
  return t.state === "running" || t.state === "hashing";
}
function taskLine(t) {
  if (!t || t.state === "idle") return "";
  var pr = t.total ? Math.min(100, Math.round((100 * (t.done || 0)) / t.total)) : null,
    running = live(t);
  var what =
    t.kind === "download"
      ? "<b>" + esc(t.repo) + '</b> <span class="muted">' + esc(t.what || "") + "</span>"
      : t.kind === "hash"
        ? "<b>" + esc(t.name || "dataset") + '</b> <span class="muted">fingerprint</span>'
        : "";
  return (
    '<div class="dlprog">' +
    (what
      ? '<div class="row"><span>' +
        what +
        "</span>" +
        (running && t.kind === "download"
          ? '<button class="btn small" data-dl-cancel="' + esc(t.id) + '" type="button">Cancel</button>'
          : "") +
        "</div>"
      : "") +
    '<div class="row"><span>' +
    esc(t.message || t.state) +
    "</span><span>" +
    (running && pr != null
      ? pr + "% · " + formatBytes(Math.min(t.done || 0, t.total)) + " of " + formatBytes(t.total)
      : "") +
    "</span></div>" +
    (running ? '<div class="bar"><i style="width:' + (pr == null ? 8 : pr) + '%"></i></div>' : "") +
    "</div>"
  );
}
function showTask() {
  var t = TASK,
    box = $("#dl-prog");
  var dls = TASKS.filter(function (x) {
    return x.kind === "download";
  })
    .slice()
    .reverse(); // newest first
  var ended = dls.filter(function (x) {
    return !live(x);
  }).length;
  if ($("#models")) renderModels();
  if ($("#datadl")) $("#datadl").innerHTML = dlRows("dataset");
  if (box)
    box.innerHTML =
      (ended
        ? '<div style="display:flex;justify-content:flex-end"><button class="btn small" id="dl-clear" type="button">Clear finished</button></div>'
        : "") + dls.slice(0, 8).map(taskLine).join("");
  var hs = TASKS.filter(function (x) {
    return x.kind === "hash";
  });
  if (hs.length) t = hs[hs.length - 1]; // the dataset line shows the newest fingerprint task
  $("#data-prog").textContent =
    t.kind === "hash" && t.state !== "idle"
      ? t.state === "hashing"
        ? t.message + (t.total ? " · " + Math.min(100, Math.round((100 * (t.done || 0)) / t.total)) + "%" : "")
        : t.message
      : "";
}
function pollTask() {
  postLaunch({ kind: "download", action: "status" })
    .then(function (r) {
      var before = {};
      TASKS.forEach(function (x) {
        before[x.id] = x.state;
      });
      var list = (r.j && r.j.tasks) || [];
      TASKS = list;
      TASK = list.length ? list[list.length - 1] : (r.j && r.j.task) || { state: "idle" };
      showTask();
      var changed = false;
      list.forEach(function (x) {
        if ((before[x.id] === "running" || before[x.id] === "hashing") && !live(x)) {
          changed = true;
          if (!(x.state === "done" && x.kind === "hash"))
            toast(
              x.state === "done"
                ? doneLine(x)
                : x.state === "cancelled"
                  ? "Cancelled."
                  : "Did not finish: " + x.message,
            ); /* a dataset fingerprinted: the table shows it, no message on top */
        }
      });
      if (changed) loadModels();
      if (list.some(live)) {
        clearTimeout(taskTimer);
        taskTimer = setTimeout(pollTask, 2000);
      }
    })
    .catch(function () {
      clearTimeout(taskTimer);
      taskTimer = setTimeout(pollTask, 5000);
    });
}
function doneLine(x) {
  /* short: the folder is on the Models or Datasets page */
  var r = x.result || {},
    n = String(x.repo || x.name || "")
      .split("/")
      .pop();
  if (x.kind === "download") return "Downloaded " + (r.dataset || n);
  return String(x.message || "Done.").split(/ (?:to|in|at) \//)[0];
}
function watchTask() {
  clearTimeout(taskTimer);
  taskTimer = setTimeout(pollTask, 400);
}

var downloadState = {
  what: "model",
  repo: "",
  rev: "",
  label: "",
  target: "",
  preview: null,
  msg: "",
  confirm: false,
  hf: null,
  hfmsg: "",
  busy: false,
};
function hfAccessHtml() {
  var h = downloadState.hf;
  if (h === null) return '<div class="dlcard"><b>Hugging Face access</b><div class="muted">Checking …</div></div>';
  if (h.signed_in)
    return (
      '<div class="dlcard"><b>Hugging Face access</b><div>Signed in' +
      (h.user ? " as <b>" + esc(h.user) + "</b>" : "") +
      (h.source === "environment"
        ? ' <span class="muted">(key from the environment)</span>'
        : h.last_login
          ? ' <span class="muted">· last sign-in ' + esc(new Date(h.last_login * 1000).toLocaleString()) + "</span>"
          : "") +
      '. <button class="btn small" id="hf-out" type="button" style="margin-left:8px">Sign out</button></div></div>'
    );
  var tip =
    '<span class="tip" tabindex="0" role="button" aria-label="What this means"><b aria-hidden="true">i</b><span class="tipbox" role="tooltip"><span class="tp">A key is only needed for private repositories and for models that ask you to accept a licence first (Llama, for example).</span><span class="tp">Create one with read access at huggingface.co/settings/tokens. It is kept in a private file in your own folders and never shown again.</span></span></span>';
  return (
    '<div class="dlcard"><b>Hugging Face access</b>' +
    tip +
    (h.problem ? '<div class="muted" style="color:var(--warn)">' + esc(h.problem) + "</div>" : "") +
    '<div class="muted" style="margin:4px 0 8px">Not signed in.</div>' +
    '<div style="display:flex;gap:8px"><input id="hf-key" type="password" autocomplete="off" spellcheck="false" placeholder="hf_…" style="flex:1"><button class="btn" id="hf-in" type="button">Sign in</button></div>' +
    (downloadState.hfmsg ? '<div style="color:var(--bad);margin-top:6px">' + esc(downloadState.hfmsg) + "</div>" : "") +
    "</div>"
  );
}
/* The account menu's Hugging Face access: the key, what it opens, and how to get one. */
function hfAccessPage() {
  var h = downloadState.hf,
    on = !!(h && h.signed_in),
    ok = ic("check", "hfok"),
    no = '<span class="hfno" aria-hidden="true">–</span>';
  var head =
    h === null
      ? '<div class="hfstat"><span class="hfdot"></span><div><b>Checking …</b></div></div>'
      : on
        ? '<div class="hfstat on"><span class="hfdot"></span><div><b>Signed in' +
          (h.user ? " as " + esc(h.user) : "") +
          "</b><span>" +
          (h.source === "environment"
            ? "Key from the environment"
            : "Key saved in your folders" +
              (h.last_login
                ? " · signed in " +
                  esc(
                    new Date(h.last_login * 1000).toLocaleDateString([], {
                      day: "numeric",
                      month: "short",
                      year: "numeric",
                    }),
                  )
                : "")) +
          "</span></div>" +
          (h.source === "environment" ? "" : '<button class="btn" id="hf-out" type="button">Sign out</button>') +
          "</div>"
        : '<div class="hfstat"><span class="hfdot"></span><div><b>Not signed in</b><span>Public models and datasets download without a key</span></div></div>';
  var form =
    on || h === null
      ? ""
      : (h.problem ? '<div class="hfwarn">' + esc(h.problem) + "</div>" : "") +
        '<label class="hflab" for="hf-key">Access key</label><div class="hfrow"><input id="hf-key" type="password" autocomplete="off" spellcheck="false" placeholder="hf_…"><button class="btn primary" id="hf-in" type="button">Sign in</button></div>' +
        (downloadState.hfmsg ? '<div class="hferr">' + esc(downloadState.hfmsg) + "</div>" : "");
  var what =
    '<div class="hfgrid"><div><h4>Without a key</h4><ul><li>' +
    ok +
    "Public models</li><li>" +
    ok +
    "Public datasets</li></ul></div>" +
    "<div><h4>With a key</h4><ul><li>" +
    (on ? ok : no) +
    "Gated models, after you accept their licence (Llama, Gemma)</li><li>" +
    (on ? ok : no) +
    "Private repositories of your account</li></ul></div></div>";
  var how = on
    ? ""
    : '<div class="hfhow"><h4>Get a key</h4><ol><li>Open <a href="https://huggingface.co/settings/tokens" target="_blank" rel="noopener">huggingface.co/settings/tokens' +
      ic("ext") +
      "</a></li><li>Create a token with <b>Read</b> access (Write works too, but Read is all ExaAI needs)</li><li>Paste it above and sign in</li></ol></div>";
  return (
    '<div class="hfpage">' +
    head +
    form +
    what +
    how +
    '<p class="hffoot">The key is kept in a private file in your own folders and is never shown again.</p></div>'
  );
}
function dlFolder(repo) {
  var wd = (state && state.workdir) || "",
    name = String(repo || "")
      .trim()
      .split("/")
      .pop();
  if (!wd || !/^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(name)) return "";
  var lab =
    downloadState.what === "dataset" && /^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(downloadState.label || "")
      ? "-" + downloadState.label
      : "";
  return wd.replace(/\/+$/, "") + (downloadState.what === "model" ? "/models/" : "/data/") + name + lab;
}
function renderDl() {
  var pv = downloadState.preview,
    running = false; // several downloads may run at once: the buttons stay available
  $("#dlbox .dlg-head b").textContent = downloadState.accessOnly
    ? "Hugging Face access"
    : downloadState.what === "dataset"
      ? "Download a dataset from Hugging Face"
      : "Download a model from Hugging Face";
  $("#dlbox").classList.toggle("hfonly", !!downloadState.accessOnly);
  if (downloadState.accessOnly) {
    $("#dlbody").innerHTML = hfAccessPage();
    return;
  } /* opened from the user menu: only the key */
  var h =
    hfAccessHtml() +
    '<div class="dlrow"><label for="dl-repo">Repository</label><input id="dl-repo" type="text" value="' +
    esc(downloadState.repo) +
    '" placeholder="' +
    (downloadState.what === "model" ? "Qwen/Qwen3-14B" : "owner/dataset-name") +
    '" spellcheck="false" autocomplete="off"><div class="sub">The name as it appears on huggingface.co (owner/name).</div></div>' +
    (downloadState.what === "dataset"
      ? '<div class="dlrow"><label for="dl-label">Version name (optional)</label><input id="dl-label" type="text" maxlength="40" value="' +
        esc(downloadState.label || "") +
        '" placeholder="for example march-2026" spellcheck="false" autocomplete="off"><div class="sub">Shown beside the version number, to tell copies of the same dataset apart. Each copy gets its own folder.</div></div>'
      : "") +
    '<div class="dlrow"><label for="dl-target">Save in this folder</label><input id="dl-target" data-path="dir" type="text" value="' +
    esc(downloadState.target) +
    '" placeholder="' +
    (downloadState.what === "dataset"
      ? "/scratch/<project>/<you>/data/my-dataset"
      : "/scratch/<project>/<you>/models/Qwen3-14B") +
    '" spellcheck="false" autocomplete="off"><div class="sub">Full path of the folder to save into. The folder is created if needed, and an interrupted download resumes here.</div></div>';
  var acts =
    '<div class="dlg-act"><button class="btn" type="button" data-dlg-cancel>Cancel</button><button class="btn" id="dl-prev" type="button"' +
    (downloadState.busy || running ? " disabled" : "") +
    ">Check size</button>" +
    '<button class="btn primary" id="dl-go" type="button"' +
    (!pv || downloadState.busy || running || (pv.large && !downloadState.confirm) ? " disabled" : "") +
    ">Download</button></div>";
  if (downloadState.msg) h += '<div style="margin-top:12px;color:var(--bad)">' + esc(downloadState.msg) + "</div>";
  if (pv) {
    h +=
      '<div class="dlcard" style="margin-top:14px"><b>' +
      esc(pv.repo) +
      '</b> <span class="muted">(' +
      esc(pv.revision) +
      (pv.sha ? " · " + esc(pv.sha) : "") +
      ")</span><div>" +
      formatBytes(pv.bytes) +
      " in " +
      pv.files +
      " file" +
      (pv.files === 1 ? "" : "s") +
      (pv.license ? " · licence " + esc(pv.license) : "") +
      (pv.skipped_bytes
        ? '<div class="muted">Leaves out ' +
          formatBytes(pv.skipped_bytes) +
          " of other copies of the same weights.</div>"
        : "") +
      "</div>" +
      (pv.gated
        ? pv.access === "granted"
          ? '<div class="muted">Gated: your key has access.</div>'
          : '<div style="color:var(--warn);margin-top:4px">' +
            (pv.access === "sign-in"
              ? "Gated: sign in above with your Hugging Face key, then check again."
              : !pv.access
                ? "Gated: access could not be checked from here. Download anyway: it stops with a clear message if your key has no access."
                : "Gated: the key you signed in with" +
                  (downloadState.hf && downloadState.hf.user
                    ? " (Hugging Face account <b>" + esc(downloadState.hf.user) + "</b>)"
                    : "") +
                  " has no access to this repository yet. Access is given per account: if you were approved on another account, sign in here with a key of that account. Otherwise accept the terms (or request access) on the repository page while signed in as that account, then check again.") +
            "</div>" +
            '<div class="chips" style="margin-top:6px">' +
            (pv.page
              ? '<a class="btn small primary" href="' +
                esc(pv.page) +
                '" target="_blank" rel="noopener">Request access on huggingface.co</a>'
              : "") +
            '<button class="btn small" id="dl-recheck" type="button">Check again</button></div>'
        : "") +
      (pv.private ? '<div class="muted">A private repository.</div>' : "") +
      '<div class="muted" style="margin-top:4px">Largest: ' +
      pv.largest
        .slice(0, 3)
        .map(function (f) {
          return esc(f.name) + " (" + formatBytes(f.bytes) + ")";
        })
        .join(", ") +
      "</div>" +
      (pv.large
        ? '<label style="display:flex;gap:8px;align-items:center;margin-top:8px"><input type="checkbox" id="dl-confirm"' +
          (downloadState.confirm ? " checked" : "") +
          "> This is a large download on this machine. Go ahead.</label>"
        : "") +
      "</div>";
  }
  $("#dlbody").innerHTML = h + acts; /* the buttons last, as the dialog's footer */
  tipify($("#dlbody"));
  showTask();
}
function loadHfStatus() {
  postLaunch({ kind: "hf", action: "status" })
    .then(function (r) {
      downloadState.hf = r.j && !r.j.error ? r.j : { signed_in: false };
      if ($("#dlbox").open) renderDl();
    })
    .catch(function () {
      downloadState.hf = { signed_in: false };
      if ($("#dlbox").open) renderDl();
    });
}
function openDl(what) {
  downloadState.accessOnly = what === "access";
  if (what === "model" || what === "dataset") {
    if (downloadState.what !== what) {
      downloadState.what = what;
      downloadState.preview = null;
      downloadState.msg = "";
    }
  }
  downloadState.hf = null;
  downloadState.hfmsg = "";
  renderDl();
  $("#dlbox").showModal();
  loadHfStatus();
  if (what === "access") {
    setTimeout(function () {
      var k = $("#hf-key");
      if (k) k.focus();
    }, 300);
  }
  pollTask();
}
$("#dlclose").addEventListener("click", function () {
  $("#dlbox").close();
});
$("#dlbody").addEventListener("input", function (e) {
  var id = e.target.id;
  if (id === "dl-repo") {
    downloadState.repo = e.target.value;
    downloadState.preview = null;
    downloadState.msg = "";
    $("#dl-go") && ($("#dl-go").disabled = true);
    var tg = $("#dl-target"),
      sug = dlFolder(downloadState.repo); // a folder of its own, filled in until the user types one
    if (tg && sug && (!tg.value || tg.value === downloadState.autoTarget)) {
      tg.value = downloadState.target = downloadState.autoTarget = sug;
    }
  } else if (id === "dl-label") {
    downloadState.label = e.target.value.trim();
    var tg2 = $("#dl-target"),
      sug2 = dlFolder(downloadState.repo);
    if (tg2 && sug2 && (!tg2.value || tg2.value === downloadState.autoTarget)) {
      tg2.value = downloadState.target = downloadState.autoTarget = sug2;
    }
  } else if (id === "dl-target") {
    downloadState.target = e.target.value;
  } else if (id === "dl-confirm") {
    downloadState.confirm = e.target.checked;
    $("#dl-go").disabled = !(downloadState.preview && (!downloadState.preview.large || downloadState.confirm));
  }
});
$("#dlbody").addEventListener("click", function (e) {
  var t = e.target.closest("button");
  if (!t) return;
  if (t.hasAttribute("data-dk")) {
    downloadState.what = t.getAttribute("data-dk");
    downloadState.preview = null;
    downloadState.msg = "";
    if (downloadState.target && downloadState.target === downloadState.autoTarget)
      downloadState.target = downloadState.autoTarget = dlFolder(downloadState.repo);
    renderDl();
    return;
  }
  if (t.id === "hf-in") {
    var key = ($("#hf-key").value || "").trim();
    downloadState.hfmsg = "";
    t.disabled = true;
    postLaunch({ kind: "hf", action: "login", key: key })
      .then(function (r) {
        $("#hf-key") && ($("#hf-key").value = "");
        if (r.j && r.j.signed_in) {
          downloadState.hf = r.j;
          downloadState.hfmsg = "";
          toast("Signed in to Hugging Face" + (r.j.user ? " as " + r.j.user : "") + ".");
        } else downloadState.hfmsg = (r.j && r.j.error) || "Could not sign in.";
        renderDl();
      })
      .catch(function () {
        downloadState.hfmsg = "The page could not reach the hub.";
        renderDl();
      });
    return;
  }
  if (t.id === "hf-out") {
    postLaunch({ kind: "hf", action: "logout" }).then(function (r) {
      downloadState.hf = { signed_in: false };
      downloadState.hfmsg = "";
      renderDl();
      toast("Signed out of Hugging Face." + (r.j && r.j.note ? " " + r.j.note : ""));
    });
    return;
  }
  if (t.id === "dl-prev" || t.id === "dl-recheck") {
    downloadState.msg = "";
    downloadState.preview = null;
    downloadState.busy = true;
    t.disabled = true;
    t.textContent = "Checking …";
    postLaunch({
      kind: "download",
      action: "preview",
      what: downloadState.what,
      repo: downloadState.repo.trim(),
      revision: "",
    })
      .then(function (r) {
        downloadState.busy = false;
        if (r.j && r.j.preview) {
          downloadState.preview = r.j.preview;
          downloadState.confirm = false;
        } else downloadState.msg = (r.j && r.j.error) || "Could not check that repository.";
        renderDl();
      })
      .catch(function () {
        downloadState.busy = false;
        downloadState.msg = "The page could not reach the hub.";
        renderDl();
      });
    return;
  }
  if (t.id === "dl-go") {
    downloadState.msg = "";
    t.disabled = true;
    postLaunch({
      kind: "download",
      action: "start",
      what: downloadState.what,
      repo: downloadState.repo.trim(),
      revision: "",
      target: downloadState.target.trim(),
      confirm_large: downloadState.confirm,
      label: downloadState.what === "dataset" ? downloadState.label || "" : "",
    })
      .then(function (r) {
        if (r.j && r.j.task) {
          TASK = r.j.task;
          TASKS = r.j.tasks || [r.j.task];
          downloadState.preview = null;
          downloadState.confirm = false;
          downloadState.repo = "";
          downloadState.target = "";
          var pg = downloadState.what === "model" ? "registry" : "datasets";
          $("#dlbox").close();
          go(pg);
          showTask();
          watchTask();
          toast("Download started.");
        } else {
          downloadState.msg = (r.j && r.j.error) || "Could not start the download.";
          renderDl();
        }
      })
      .catch(function () {
        downloadState.msg = "The page could not reach the hub.";
        renderDl();
      });
    return;
  }
  if (t.id === "dl-clear") {
    postLaunch({ kind: "download", action: "clear" }).then(function (r) {
      TASKS = (r.j && r.j.tasks) || [];
      TASK = TASKS.length ? TASKS[TASKS.length - 1] : { state: "idle" };
      showTask();
    });
    return;
  }
  if (t.hasAttribute("data-dl-cancel")) {
    postLaunch({ kind: "download", action: "cancel", id: t.getAttribute("data-dl-cancel") }).then(function () {
      watchTask();
    });
    return;
  }
});

var datasetDraft = { name: "", path: "", note: "", msg: "" };
function dataPathText(v) {
  /* the last two parts of a version's folder or file, with the full path on hover */
  var tail = (v.path || "").split("/").filter(Boolean).slice(-2).join("/");
  return '<span class="mono" title="' + esc(v.path) + '">' + esc(tail) + "</span>";
}
function dataSourceCell(v) {
  /* where a version came from, then where its files are; what it was made from shows in the name tree */
  var type = v.source && v.source.type;
  if (type === "huggingface") {
    var rev = v.source.revision && v.source.revision !== "main" ? " @ " + esc(v.source.revision) : "";
    return "Hugging Face " + esc(v.source.repo) + rev;
  }
  if (type === "upload") return 'Uploaded from this computer<div class="dpath">' + dataPathText(v) + "</div>";
  return dataPathText(v);
}
function dataRows() {
  var ds = (pathOpts && pathOpts.datasets) || [],
    rows = [],
    n = 0,
    cnt = { all: 0, tokenized: 0, raw: 0 },
    hits = [];
  ds.forEach(function (d) {
    d.versions.forEach(function (v, i) {
      n++;
      var isClean = (v.source && v.source.type === "cleaned") || /^Cleaned from /.test(v.note || ""),
        kind = v.kind === "tokenized" ? "tokenized" : "raw";
      cnt.all++;
      cnt[kind]++;
      if (
        rfHit(
          "d",
          [d.name, "v" + v.version, v.label, v.note, v.path, v.source && v.source.repo, v.layout, v.tokenizer].join(
            " ",
          ),
          kind,
          isClean
            ? "cleaned"
            : v.source && v.source.type === "huggingface"
              ? "huggingface"
              : v.source && v.source.type === "upload"
                ? "upload"
                : "folder",
        )
      )
        hits.push({ d: d, v: v, i: i });
    });
  });
  var prevD = null,
    arranged = arrangeDataHits(hits, ds);
  arranged.hits.forEach(function (h, at) {
    h.links = arranged.links[at];
  });
  pageOf("d", arranged.hits).forEach(function (h) {
    var d = h.d,
      v = h.v,
      i = h.i,
      first = prevD !== d;
    prevD = d;
    var src = dataSourceCell(v);
    var cleaned = (v.source && v.source.type === "cleaned") || /^Cleaned from /.test(v.note || "");
    var content = [
      v.kind === "tokenized" ? "tokenized" : cleaned ? "cleaned" : "raw",
      v.layout || "",
      v.rows != null ? Number(v.rows).toLocaleString() + " rows" : "",
      v.seq_len ? "seq " + v.seq_len : "",
      modelName(v.tokenizer),
      formatBytes(v.bytes),
      partsLine(v.parts),
    ]
      .filter(Boolean)
      .join(" · ");
    rows.push(
      '<tr data-side="data|' +
        esc(d.name) +
        "|" +
        v.version +
        '">' +
        lineageTd(d, arranged.lin, arranged.fold, first, h.links) +
        "</td><td>v" +
        v.version +
        (v.label ? " <b>" + esc(v.label) + "</b>" : "") +
        (i === 0 ? ' <span class="chip">latest</span>' : "") +
        '<div class="muted" style="font-size:13px">' +
        ago(v.created) +
        '</div></td><td class="muted">' +
        esc(content) +
        (v.note
          ? '<div title="' +
            esc(v.note) +
            '" style="font-size:13px">' +
            esc(v.note.length > 70 ? v.note.slice(0, 70) + "…" : v.note) +
            "</div>"
          : "") +
        '</td><td class="muted">' +
        src +
        "</td>" +
        '<td class="dact"><div class="runact">' +
        (function () {
          var a = ' data-n="' + esc(d.name) + '" data-v="' + v.version + '"';
          return (
            '<button type="button" class="ria" data-dv="rows"' +
            a +
            ' aria-label="View rows" title="View rows">' +
            ic("eye") +
            "</button>" +
            '<button type="button" class="ria" data-dv="download"' +
            a +
            ' aria-label="Download to this computer" title="Download to this computer">' +
            ic("down") +
            "</button>" +
            '<button type="button" class="ria" data-dv="edit"' +
            a +
            ' aria-label="Edit" title="Edit">' +
            ic("pen") +
            "</button>" +
            '<button type="button" class="ria rdel" data-dv="delete"' +
            a +
            /* Delete destroys the files; Remove only takes the version off the list */
            (v.deletable
              ? ' aria-label="Delete" title="Delete this version and its files'
              : ' aria-label="Remove" title="Remove this version from the list. Its files are outside your run folder or shared, so they stay') +
            '">' +
            ic("trash") +
            "</button>" +
            rowMenu(
              "d|" + d.name + "|" + v.version,
              ['<button type="button" class="btn small" data-dv="verify"' + a + ">Verify</button>"]
                .concat(
                  v.kind !== "tokenized"
                    ? [
                        '<button type="button" class="btn small" data-dv="tok"' +
                          a +
                          ' data-p="' +
                          esc((v.parts && v.parts.train) || v.path) +
                          '" data-pv="' +
                          esc((v.parts && v.parts.val) || "") +
                          '" data-lay="' +
                          esc(v.layout || "") +
                          '">Tokenize</button>',
                      ]
                    : [],
                )
                .concat(
                  i === 0
                    ? [
                        '<button type="button" class="btn small" data-dv="new"' +
                          a +
                          ' data-p="' +
                          esc(v.path) +
                          '">New version</button>',
                      ]
                    : [],
                ),
            )
          );
        })() +
        "</div></td></tr>",
    );
  });
  $("#datacount").textContent = n;
  rfTabs("d", cnt);
  if (!rows.length && n) return emptyRow(5, "No datasets match", "Clear the filter to see all of them.");
  return rows.length
    ? rows.join("")
    : (UP && UP.kind === "data") ||
        TASKS.some(function (t) {
          return t.kind === "download" && t.what === "dataset" && live(t);
        })
      ? ""
      : emptyRow(5, "No datasets yet");
}
function renderData() {
  $("#datarows").innerHTML = dataRows();
  renderRegSum();
  showTask();
  sideMark();
}
function dataPathRow(tok) {
  /* the folder to register: a tokenized cache, or raw data (which may hold its own train / validation / test parts) */
  var sub = tok
    ? "A folder that Tokenize wrote: metadata.json and .parquet files. Its rows, sequence length and tokenizer are read from it."
    : "Your raw data, or a tokenized cache folder. Every file is read once to fingerprint it, in the background. Files or folders named train, validation (val, dev) and test inside it are kept apart as those parts.";
  return (
    '<div class="dlrow"><label for="dv-path">' +
    (tok ? "Tokenized cache folder" : "Folder or file") +
    '</label><input id="dv-path" type="text" data-path="data" value="' +
    esc(datasetDraft.path) +
    '" placeholder="' +
    (tok ? "/scratch/<project>/<you>/data/cache/mydata-qwen3-4096" : "/scratch/<project>/<you>/data/train.jsonl") +
    '" spellcheck="false" autocomplete="off"><div class="sub">' +
    sub +
    "</div></div>"
  );
}
function dataOtherRows() {
  /* validation and test from other folders, behind a switch: most data has them inside its own folder or has none */
  var on = !!datasetDraft.other;
  var box = function (id, label, value) {
    return (
      '<label for="' +
      id +
      '">' +
      label +
      '</label><input id="' +
      id +
      '" type="text" data-path="data" value="' +
      esc(value || "") +
      '" placeholder="when it is not inside the folder above" spellcheck="false" autocomplete="off">'
    );
  };
  return (
    '<div class="dlrow">' +
    switchHtml("dv-otheron", on, "Validation and test are in other folders") +
    "</div>" +
    '<div class="dlrow" id="dv-other"' +
    (on ? "" : " hidden") +
    ">" +
    box("dv-val", "Validation (optional)", datasetDraft.val) +
    box("dv-test", '<span style="display:block;margin-top:8px">Test (optional)</span>', datasetDraft.test) +
    '<div class="sub">Held out: training never reads the test part. Score the finished model on it under Evaluation.</div></div>'
  );
}
function dataSplitRow() {
  /* make the missing parts from the training rows; hidden when the parts come from other folders */
  var on = !!datasetDraft.hold,
    pct = function (id, value, label, gap) {
      return (
        '<input id="' +
        id +
        '" type="number" min="0" max="49" step="0.5" value="' +
        esc(value != null ? value : 2) +
        '" style="width:80px' +
        (gap ? ";margin-left:12px" : "") +
        '"><span class="muted">% ' +
        label +
        "</span>"
      );
    };
  return (
    '<div class="dlrow" id="dv-hold"' +
    (datasetDraft.other ? " hidden" : "") +
    ">" +
    switchHtml("dv-holdon", on, "Split into training, validation and test") +
    '<div class="chips" style="' +
    (on ? "" : "display:none;") +
    'margin-top:8px" id="dv-holdpct">' +
    pct("dv-hval", datasetDraft.hval, "validation", false) +
    pct("dv-htest", datasetDraft.htest, "test", true) +
    "</div>" +
    '<div class="sub">Only the parts the data does not have yet are made, the same way every time, into _splits/held next to it. Works on row files up to 4 GB and on pictures in class folders; for bigger data use More, Split data.</div></div>'
  );
}
function dataNameRows() {
  /* name (an existing one adds a version) and note */
  var names = ((pathOpts && pathOpts.datasets) || []).map(function (d) {
    return '<option value="' + esc(d.name) + '">';
  });
  return (
    '<div class="dlrow"><label for="dv-name">Name</label><input id="dv-name" type="text" list="dv-names" value="' +
    esc(datasetDraft.name) +
    '" placeholder="Filled in from the folder" spellcheck="false" autocomplete="off"><datalist id="dv-names">' +
    names.join("") +
    '</datalist><div class="sub">Letters, digits, . _ - . Pick an existing name from the list to add a new version of it.</div></div>' +
    '<div class="dlrow"><label for="dv-note">Note (optional)</label><textarea id="dv-note" rows="2" maxlength="2000" placeholder="What changed in this version">' +
    esc(datasetDraft.note) +
    "</textarea></div>"
  );
}
function renderDataDlg() {
  var tok = !!datasetDraft.tokenized;
  $("#databox-title").textContent = tok ? "Add tokenized data" : "Add a dataset folder";
  $("#databody").innerHTML =
    dataPathRow(tok) +
    (tok ? "" : dataOtherRows() + dataSplitRow()) +
    dataNameRows() +
    (datasetDraft.msg ? '<div style="color:var(--bad)">' + esc(datasetDraft.msg) + "</div>" : "");
  tipify($("#databody"));
  $("#datago").disabled = false;
}
function openData(name, path, tokenized) {
  datasetDraft = { name: name || "", path: path || "", note: "", msg: "", named: !!name, tokenized: !!tokenized };
  renderDataDlg();
  $("#databox").showModal();
}
$("#dataclose").addEventListener("click", function () {
  $("#databox").close();
});
$("#databody").addEventListener("input", function (e) {
  var id = e.target.id;
  if (id === "dv-name") {
    datasetDraft.name = e.target.value;
    datasetDraft.named = !!e.target.value;
  } else if (id === "dv-path") {
    datasetDraft.path = e.target.value;
    if (!datasetDraft.named) {
      var base = e.target.value
        .replace(/\/+$/, "")
        .split("/")
        .pop()
        .replace(/\.(jsonl?|parquet|csv|arrow|txt)$/i, "")
        .replace(/[^A-Za-z0-9._-]+/g, "-")
        .replace(/^[-.]+/, "")
        .slice(0, 64);
      datasetDraft.name = base;
      var ni = $("#dv-name");
      if (ni) ni.value = base;
    }
  } else if (id === "dv-note") datasetDraft.note = e.target.value;
  else if (id === "dv-val") datasetDraft.val = e.target.value;
  else if (id === "dv-test") datasetDraft.test = e.target.value;
  else if (id === "dv-hval") datasetDraft.hval = e.target.value;
  else if (id === "dv-htest") datasetDraft.htest = e.target.value;
});
$("#databody").addEventListener("change", function (e) {
  if (e.target.id === "dv-otheron") showOtherFolders(e.target.checked);
  if (e.target.id === "dv-holdon") {
    datasetDraft.hold = e.target.checked;
    $("#dv-holdpct").style.display = e.target.checked ? "" : "none";
  }
});
function showOtherFolders(on) {
  /* parts in other folders: show their boxes and hide the split, which would only make parts that are given */
  datasetDraft.other = on;
  $("#dv-other").hidden = !on;
  $("#dv-hold").hidden = on;
}
$("#datago").addEventListener("click", function () {
  $("#datago").disabled = true;
  datasetDraft.msg = "";
  var D = datasetDraft,
    f = { kind: "dataset", action: "add", name: D.name.trim(), path: D.path.trim(), note: D.note };
  if (D.tokenized) f.tokenized = true;
  if (D.other && (D.val || "").trim()) f.val_path = D.val.trim();
  if (D.other && (D.test || "").trim()) f.test_path = D.test.trim();
  if (D.hold && !D.other) {
    f.hold_val = D.hval != null ? D.hval : 2;
    f.hold_test = D.htest != null ? D.htest : 2;
  }
  postLaunch(f)
    .then(function (r) {
      if (r.j && r.j.task) {
        TASK = r.j.task;
        $("#databox").close();
        showTask();
        watchTask();
        if (r.j.warning) toast(r.j.warning);
        else if (r.j.parts) toast("Registering with " + partsText(r.j.parts) + ".");
      } else {
        datasetDraft.msg = (r.j && r.j.error) || "Could not register that.";
        renderDataDlg();
      }
    })
    .catch(function () {
      datasetDraft.msg = "The page could not reach the hub.";
      renderDataDlg();
    });
});
/* New version opens in the side panel too: register the current files of a folder as the next version */
function newVersion(n, ver, path) {
  var f = findData(n, ver);
  if (!f) {
    openData(n, path);
    return;
  }
  var next =
    Math.max.apply(
      null,
      f.d.versions.map(function (x) {
        return +x.version || 0;
      }),
    ) + 1;
  sideOpen({
    key: "data|" + n + "|" + ver,
    sub: "New version · v" + next,
    title: n,
    editing: true,
    html:
      '<div class="pedit"><div class="srow"><label class="lbl req" for="nv-path">Folder or file</label><input id="nv-path" type="text" data-path="data" value="' +
      esc(path || "") +
      '" spellcheck="false" autocomplete="off"><div class="sub">Every file is read once to fingerprint it, in the background. Unchanged files give no new version.</div></div>' +
      '<div class="srow"><label class="lbl" for="nv-note">Note (optional)</label><textarea id="nv-note" rows="4" maxlength="2000" style="width:100%" placeholder="What changed in this version"></textarea></div>' +
      '<div id="nv-msg" class="sub" style="color:var(--danger,#da1e28)"></div></div>',
    actions: [
      xb("", 'id="nv-save" data-n="' + esc(n) + '" data-v="' + esc(ver) + '"', "Register v" + next),
      xb("x2", 'id="nv-cancel" data-n="' + esc(n) + '" data-v="' + esc(ver) + '"', "Cancel"),
    ],
  });
  tipify($("#rpbody"));
}
document.addEventListener("click", function (e) {
  var t = e.target.closest && e.target.closest("#nv-save,#nv-cancel");
  if (!t) return;
  var n = t.getAttribute("data-n"),
    ver = t.getAttribute("data-v");
  if (t.id === "nv-cancel") {
    analyseData(n, ver);
    return;
  }
  var path = $("#nv-path").value.trim();
  if (!path) {
    $("#nv-msg").textContent = "Give the folder or file to register.";
    return;
  }
  t.disabled = true;
  $("#nv-msg").textContent = "";
  postLaunch({ kind: "dataset", action: "add", name: n, path: path, note: $("#nv-note").value })
    .then(function (r) {
      t.disabled = false;
      if (r.j && r.j.task) {
        TASK = r.j.task;
        if (RS) RS.editing = false;
        analyseData(n, ver);
        showTask();
        watchTask();
      } else $("#nv-msg").textContent = (r.j && r.j.error) || "Could not register that.";
    })
    .catch(function () {
      t.disabled = false;
      $("#nv-msg").textContent = "The page could not reach the hub.";
    });
});
function downloadFiles(form, label) {
  /* ask the hub for a one-time link to the folder, then let the browser save it (a folder comes as one .tar file) */
  api("api/files", {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Requested-With": "bhaskera" },
    body: JSON.stringify(form),
  })
    .then(function (r) {
      if (!(r.j && r.j.url)) return toast((r.j && r.j.error) || "That cannot be downloaded.");
      var link = document.createElement("a");
      link.href = r.j.url;
      link.download = "";
      document.body.appendChild(link);
      link.click();
      link.remove();
      toast("Downloading " + label + " to this computer. Your browser shows how far it is.");
    })
    .catch(function () {
      toast("The page could not reach the hub.");
    });
}
document.addEventListener("click", function (e) {
  var b = e.target.closest && e.target.closest("button[data-mdown]");
  if (!b) return;
  var path = b.getAttribute("data-mdown");
  downloadFiles({ what: "model", path: path }, path.split("/").filter(Boolean).pop());
});
function dataAct(e) {
  var t = e.target.closest("button[data-dv]");
  if (!t) return;
  var a = t.getAttribute("data-dv"),
    n = t.getAttribute("data-n");
  if (a === "download") {
    downloadFiles({ what: "data", name: n, version: t.getAttribute("data-v") }, n + " v" + t.getAttribute("data-v"));
    return;
  }
  if (a === "new") {
    closeRowMenus();
    newVersion(n, t.getAttribute("data-v"), t.getAttribute("data-p"));
    return;
  }
  if (a === "tok") {
    closeRowMenus();
    var rf = launchForm.rc,
      lay = t.getAttribute("data-lay") || "";
    launchForm.hours = "";
    rf.prepOnly = true;
    rf.dataMode = "raw";
    rf.raw.train = t.getAttribute("data-p");
    rf.raw.val = t.getAttribute("data-pv") || "";
    rf.raw.pick = n + " v" + t.getAttribute("data-v");
    rf.raw.format = "";
    if (lay === "image_folder") {
      rf.kind = "multimodal";
      rf.raw.format = "caption";
      if (rf.mods.indexOf("image") < 0) rf.mods = ["image"];
    } else if (
      [
        "chatml",
        "alpaca",
        "sharegpt",
        "prompt_completion",
        "dolly",
        "qa",
        "scored_response",
        "tool_calling",
        "reasoning",
      ].indexOf(lay) >= 0
    )
      rf.raw.format = lay;
    openStart("recipe");
    return;
  }
  if (a === "verify") {
    closeRowMenus();
    postLaunch({ kind: "dataset", action: "verify", name: n, version: t.getAttribute("data-v") })
      .then(function (r) {
        var j = r.j || {};
        if (j.error) {
          toast(j.error);
          return;
        }
        if (j.available) {
          var sm = t.closest(".rowmenu"),
            tb = (sm && sm.querySelector("summary")) || t;
          if (tb.isConnected) copiedTick(tb, "Verified");
          return;
        } /* the tick on the row says it */
        toast(
          n +
            " v" +
            j.version +
            ": not found in " +
            j.path +
            (j.problem ? " (" + j.problem + ")" : j.files === 0 ? " (the folder is empty)" : ""),
        );
      })
      .catch(function () {
        toast("The page could not reach the hub.");
      });
    return;
  }
  if (a === "edit") {
    closeRowMenus();
    editData(n, t.getAttribute("data-v"));
    return;
  }
  if (a === "rows") {
    closeRowMenus();
    viewRows(n, t.getAttribute("data-v"), 0);
    return;
  }
  if (a === "delete") {
    postLaunch({ kind: "dataset", action: "delete", name: n, version: t.getAttribute("data-v") }).then(function (r) {
      var j = r.j || {};
      toast(
        j.deleted
          ? "Deleted " + n + " v" + j.version + " and its files."
          : j.removed
            ? "Deleted " + n + " v" + j.version + " from the list. Its files stay: " + j.why + "."
            : j.error || "Could not delete that.",
        j.deleted ? { check: true } : undefined,
      );
      if (j.removed && RS && RS.key === "data|" + n + "|" + j.version) sideClose();
      loadModels();
    });
    return;
  }
  if (a === "remove") {
    if (t.getAttribute("data-sure") !== "1") {
      var keep = t.innerHTML;
      t.setAttribute("data-sure", "1");
      t.innerHTML = "Sure? Remove";
      setTimeout(function () {
        t.removeAttribute("data-sure");
        t.innerHTML = keep;
      }, 4000);
      return;
    }
    postLaunch({ kind: "dataset", action: "remove", name: n, version: t.getAttribute("data-v") }).then(function (r) {
      toast(
        r.j && r.j.removed
          ? "Removed " + n + " v" + r.j.version + " from the list. The files were not touched."
          : (r.j && r.j.error) || "Could not remove that.",
      );
      loadModels();
    });
  }
}
$("#datarows").addEventListener("click", dataAct);
$("#rpanel").addEventListener("click", dataAct);

/* Edit opens in the side panel itself: the form replaces the details, Cancel goes back to them. The panel does not refresh while editing. */
function editData(n, ver) {
  var f = findData(n, ver);
  if (!f) return;
  sideOpen({
    key: "data|" + n + "|" + ver,
    sub: "Edit dataset · v" + ver,
    title: n,
    editing: true,
    html:
      '<div class="pedit"><div class="srow"><label class="lbl req" for="de-name">Name</label><input id="de-name" type="text" maxlength="64" value="' +
      esc(n) +
      '"><div class="sub">Renames every version of this dataset. Letters, digits, _, - and . only. Runs already finished keep the old name in their records.</div></div>' +
      '<div class="srow"><label class="lbl" for="de-label">Version name for v' +
      esc(ver) +
      '</label><input id="de-label" type="text" maxlength="40" value="' +
      esc(f.v.label || "") +
      '" placeholder="for example march-2026"><div class="sub">Optional. Shown beside the version number.</div></div>' +
      '<div class="srow"><label class="lbl" for="de-note">Note for v' +
      esc(ver) +
      '</label><textarea id="de-note" rows="5" maxlength="2000" style="width:100%">' +
      esc(f.v.note || "") +
      "</textarea></div>" +
      '<div id="de-msg" class="sub" style="color:var(--danger,#da1e28)"></div></div>',
    actions: [
      xb("", 'id="de-save" data-n="' + esc(n) + '" data-v="' + esc(ver) + '"', "Save"),
      xb("x2", 'id="de-cancel" data-n="' + esc(n) + '" data-v="' + esc(ver) + '"', "Cancel"),
    ],
  });
  tipify($("#rpbody"));
  var i = $("#de-name");
  if (i) i.focus();
}
document.addEventListener("click", function (e) {
  var t = e.target.closest && e.target.closest("#de-save,#de-cancel");
  if (!t) return;
  var n = t.getAttribute("data-n"),
    ver = t.getAttribute("data-v");
  if (t.id === "de-cancel") {
    analyseData(n, ver);
    return;
  }
  var nn = $("#de-name").value.trim();
  t.disabled = true;
  postLaunch({
    kind: "dataset",
    action: "edit",
    name: n,
    version: ver,
    new_name: nn,
    note: $("#de-note").value,
    label: $("#de-label").value.trim(),
  })
    .then(function (r) {
      t.disabled = false;
      if (r.j && r.j.ok) {
        toast(r.j.renamed ? "Renamed " + n + " to " + r.j.name + "." : "Saved.");
        var nm = r.j.name || nn || n;
        RS.editing = false;
        loadModels().then(function () {
          if (findData(nm, ver)) analyseData(nm, ver);
          else sideClose();
        });
      } else $("#de-msg").textContent = (r.j && r.j.error) || "Could not save that.";
    })
    .catch(function () {
      t.disabled = false;
      $("#de-msg").textContent = "The page could not reach the hub.";
    });
});
/* a picture, sound or video in a dataset row: a View button; the file is fetched whole, then shown in a viewer over the rows.
   Fetching first (not streaming from the server) works for every type behind any tunnel, and a refusal shows the server's own reason. */
function mediaUrl(n, v, row, c) {
  return (
    "api/media?name=" +
    encodeURIComponent(n) +
    "&version=" +
    encodeURIComponent(v) +
    "&row=" +
    row +
    "&col=" +
    encodeURIComponent(c)
  );
}
var MKINDW = { image: "picture", audio: "sound", video: "video" };
function mediaCell(n, v, row, c, kind, text) {
  return (
    '<button type="button" class="btn small" data-mview="' +
    esc(mediaUrl(n, v, row, c)) +
    '" data-mkind="' +
    esc(kind) +
    '" data-mtitle="' +
    esc(c + " · row " + row) +
    '" title="' +
    esc(typeof text === "string" ? text : "") +
    '">View</button>'
  );
}
function mediaClose() {
  document.querySelectorAll(".mbig").forEach(function (o) {
    if (o._url) URL.revokeObjectURL(o._url);
    o.remove();
  });
}
function mediaOpen(b) {
  mediaClose();
  var kind = b.getAttribute("data-mkind"),
    o = document.createElement("div");
  o.className = "mbig";
  o.innerHTML =
    '<div class="mbox" role="dialog" aria-label="' +
    esc(b.getAttribute("data-mtitle")) +
    '"><div class="mhd"><b>' +
    esc(b.getAttribute("data-mtitle")) +
    '</b><span class="grow"></span><span class="mdl"></span><button type="button" class="ibtn mx" aria-label="Close">' +
    ic("close") +
    '</button></div><div class="mbody"><div class="muted">Loading the ' +
    (MKINDW[kind] || "file") +
    "…</div></div></div>";
  var ab = $("#anabox");
  (ab && ab.open ? ab : document.body).appendChild(
    o,
  ); /* inside the rows dialog when it is open (it sits on top of the page) */
  var body = o.querySelector(".mbody"),
    fname = "file";
  fetch(b.getAttribute("data-mview"), { credentials: "same-origin" })
    .then(function (r) {
      var cd = r.headers.get("Content-Disposition") || "",
        m = /filename="([^"]+)"/.exec(cd);
      if (m) fname = m[1];
      if (!r.ok)
        return r.text().then(function (t) {
          throw new Error(t || "The file could not be read.");
        });
      return r.blob();
    })
    .then(function (blob) {
      if (!o.isConnected) return;
      var u = URL.createObjectURL(blob);
      o._url = u;
      o.querySelector(".mdl").innerHTML =
        '<a class="btn small" href="' + u + '" download="' + esc(fname) + '">Download</a>';
      var el =
        kind === "image"
          ? '<img alt="" src="' + u + '">'
          : kind === "audio"
            ? '<audio controls autoplay src="' + u + '"></audio>'
            : '<video controls autoplay src="' + u + '"></video>';
      body.innerHTML = el + '<div class="mcap">' + esc(fname) + " · " + formatBytes(blob.size) + "</div>";
      var me = body.querySelector("img,audio,video");
      me.addEventListener("error", function () {
        body.innerHTML =
          '<div class="note-card">This browser cannot show this ' +
          (MKINDW[kind] || "file") +
          " (" +
          esc(blob.type || "unknown type") +
          "). Use Download to open it on your computer.</div>";
      });
    })
    .catch(function (err) {
      if (o.isConnected)
        body.innerHTML =
          '<div class="note-card">' +
          esc(String((err && err.message) || err || "The file could not be read.").slice(0, 300)) +
          "</div>";
    });
}
document.addEventListener("click", function (e) {
  var b = e.target.closest && e.target.closest("[data-mview]");
  if (b) {
    e.preventDefault();
    mediaOpen(b);
    return;
  }
  if (e.target.closest && e.target.closest(".mbig .mx")) {
    mediaClose();
    return;
  }
  if (e.target.classList && e.target.classList.contains("mbig")) mediaClose();
});
document.addEventListener("keydown", function (e) {
  if (e.key === "Escape" && document.querySelector(".mbig")) mediaClose();
});
function viewRows(n, v, off) {
  mediaClose();
  openAna("Rows: " + n + " v" + v, '<div class="note-card">Reading rows…</div>');
  postLaunch({ kind: "dataset", action: "rows", name: n, version: v, offset: off, limit: 20 })
    .then(function (r) {
      var j = r.j || {};
      if (!j.rows) {
        $("#anabody").innerHTML = '<div class="note-card">' + esc(j.error || "Could not read the rows.") + "</div>";
        return;
      }
      if (!j.rows.length) {
        $("#anabody").innerHTML = '<div class="note-card">No rows here.</div>';
        return;
      }
      var first = j.rows[0]["#"],
        last = j.rows[j.rows.length - 1]["#"];
      var nav =
        '<div style="display:flex;align-items:center;gap:8px;margin-bottom:10px"><span class="muted">Rows ' +
        first.toLocaleString() +
        "–" +
        last.toLocaleString() +
        (j.total != null ? " of " + Number(j.total).toLocaleString() : "") +
        '</span><span style="flex:1"></span>' +
        '<button class="btn small" type="button" data-rowsnav="' +
        Math.max(0, off - 20) +
        '"' +
        (off > 0 ? "" : " disabled") +
        ">Previous</button>" +
        '<button class="btn small" type="button" data-rowsnav="' +
        (off + 20) +
        '"' +
        (j.more ? "" : " disabled") +
        ">Next</button></div>";
      var cell = function (x) {
        return x == null ? '<span class="muted">–</span>' : esc(typeof x === "string" ? x : JSON.stringify(x));
      };
      var tbl =
        '<div style="overflow:auto;max-height:65vh;border:1px solid var(--border)"><table class="rowsview"><thead><tr>' +
        j.columns
          .map(function (c) {
            return "<th>" + esc(c) + "</th>";
          })
          .join("") +
        "</tr></thead><tbody>" +
        j.rows
          .map(function (row) {
            return (
              "<tr>" +
              j.columns
                .map(function (c) {
                  var mk = row._media && row._media[c];
                  return (
                    "<td" +
                    (c === "#" ? ' class="num muted"' : "") +
                    ">" +
                    (mk ? mediaCell(n, v, row["#"], c, mk, row[c]) : cell(row[c])) +
                    "</td>"
                  );
                })
                .join("") +
              "</tr>"
            );
          })
          .join("") +
        "</tbody></table></div>";
      $("#anabody").innerHTML = nav + tbl;
      $("#anabody").setAttribute("data-rows", JSON.stringify([n, v]));
    })
    .catch(function () {
      $("#anabody").innerHTML = '<div class="note-card">The page could not reach the hub.</div>';
    });
}
document.addEventListener("click", function (e) {
  var b = e.target.closest && e.target.closest("[data-rowsnav]");
  if (!b || b.disabled) return;
  var nv = JSON.parse($("#anabody").getAttribute("data-rows") || "null");
  if (nv) viewRows(nv[0], nv[1], +b.getAttribute("data-rowsnav"));
});
