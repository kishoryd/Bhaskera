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
/* a download in progress as a row of the Models or Datasets table, laid out like the rows under it */
function dlRows(what) {
  return TASKS.filter(function (t) {
    return t.kind === "download" && t.what === what && live(t);
  })
    .map(function (t) {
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
  var b = e.target.closest && e.target.closest("[data-dl-cancel]");
  if (!b || b.closest("#dlbody")) return;
  b.disabled = true;
  postLaunch({ kind: "download", action: "cancel", id: b.getAttribute("data-dl-cancel") }).then(function () {
    watchTask();
  });
});
