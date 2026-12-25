/* ---- registered models ---- */
var regModels = null,
  pathOpts = null;
function loadModels() {
  return fetch("api/launch", { cache: "no-store" })
    .then(function (r) {
      return r.json();
    })
    .then(function (o) {
      regModels = o.models || [];
      pathOpts = o;
      renderModels();
      renderMenus();
      renderData();
      keep("launch", o);
      sideRefresh();
    })
    .catch(function () {});
}
$("#guideclose").addEventListener("click", function () {
  $("#guide").close();
});
/* a download in progress as a row of the Models or Datasets table, laid out like the rows under it; one that failed stays,
   with the reason, until it is tried again or dismissed */
function dlFailed(t, what) {
  var repo = String(t.repo || ""),
    acts =
      '<td><div class="runact"><button class="btn small" data-dl-retry="' +
      esc(t.id) +
      '" type="button">Try again</button><button class="btn small" data-dl-dismiss="' +
      esc(t.id) +
      '" type="button">Dismiss</button></div></td>',
    why = '<span style="color:var(--bad)">Did not finish: ' + esc(t.message || "the download stopped") + "</span>";
  return (
    '<tr class="dlrowt"><td><b>' +
    esc(repo.split("/").pop()) +
    "</b></td>" +
    (what === "model"
      ? '<td class="ell" colspan="4" title="' + esc(t.message || "") + '">' + why + "</td>"
      : '<td class="ell" colspan="2" title="' +
        esc(t.message || "") +
        '">' +
        why +
        '</td><td class="muted">Hugging Face ' +
        esc(repo) +
        "</td>") +
    acts +
    "</tr>"
  );
}
function dlRows(what) {
  return TASKS.filter(function (t) {
    return t.kind === "download" && t.what === what && (live(t) || t.state === "failed");
  })
    .map(function (t) {
      if (t.state === "failed") return dlFailed(t, what);
      var pr = t.total ? Math.min(100, Math.round((100 * (t.done || 0)) / t.total)) : null,
        tg = t.target || "",
        repo = String(t.repo || "");
      var prog =
        '<span class="dlcell"><span class="dlspin" aria-hidden="true"></span><span class="dlbar"><i style="width:' +
        (pr == null ? 4 : pr) +
        '%"></i></span><span class="dlpct">' +
        (pr == null ? "…" : pr + "%") +
        "</span></span>";
      var size = t.total ? formatBytes(Math.min(t.done || 0, t.total)) + " of " + formatBytes(t.total) : "";
      var cancel =
        '<td><div class="runact"><button class="btn small" data-dl-cancel="' +
        esc(t.id) +
        '" type="button">Cancel</button></div></td>';
      if (what === "model")
        return (
          '<tr class="dlrowt" title="' +
          esc(t.message || "Downloading") +
          '"><td><b>' +
          esc(repo.split("/").pop()) +
          '</b></td><td class="muted ell" title="' +
          esc(repo) +
          '">Hugging Face · ' +
          esc(repo) +
          "</td>" +
          '<td class="mono muted ell" title="' +
          esc(tg) +
          '">' +
          esc(tg.split("/").slice(-2).join("/")) +
          '</td><td class="num muted" title="' +
          esc(size) +
          '">' +
          (t.total ? formatBytes(t.total) : "") +
          '</td><td style="padding-left:24px" title="' +
          esc(size) +
          '">' +
          prog.replace('class="dlbar"', 'class="dlbar sm"') +
          "</td>" +
          cancel +
          "</tr>"
        );
      return (
        '<tr class="dlrowt" title="' +
        esc(t.message || "Downloading") +
        '"><td><b>' +
        esc(repo.split("/").pop()) +
        '</b></td><td class="muted">Downloading</td><td>' +
        prog +
        (size ? ' <span class="muted" style="margin-left:8px">' + size + "</span>" : "") +
        "</td>" +
        '<td class="muted">Hugging Face ' +
        esc(repo) +
        "</td>" +
        cancel +
        "</tr>"
      );
    })
    .join("");
}
document.addEventListener("click", function (e) {
  var b = e.target.closest && e.target.closest("[data-dl-retry],[data-dl-dismiss]");
  if (!b) return;
  var id = b.getAttribute("data-dl-retry") || b.getAttribute("data-dl-dismiss"),
    t = TASKS.filter(function (x) {
      return x.id === id;
    })[0];
  b.disabled = true;
  var dismiss = postLaunch({ kind: "download", action: "clear", id: id });
  if (b.hasAttribute("data-dl-dismiss") || !t) return dismiss.then(watchTask);
  /* the size was confirmed when it was first started; it continues from the files already there */
  dismiss
    .then(function () {
      return postLaunch({
        kind: "download",
        action: "start",
        what: t.what,
        repo: t.repo,
        revision: t.revision,
        target: t.target,
        name: t.name || "",
        label: t.label || "",
        confirm_large: true,
      });
    })
    .then(function (r) {
      if (r && r.j && r.j.ok === false) toast(r.j.error || "Could not start it again.");
      watchTask();
    });
});
document.addEventListener("click", function (e) {
  var b = e.target.closest && e.target.closest("[data-dl-cancel]");
  if (!b || b.closest("#dlbody")) return;
  b.disabled = true;
  postLaunch({ kind: "download", action: "cancel", id: b.getAttribute("data-dl-cancel") }).then(function () {
    watchTask();
  });
});
