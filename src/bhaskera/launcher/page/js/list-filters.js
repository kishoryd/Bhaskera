/* ---- filters of the Models and Datasets pages: text, a tab and sources, like the Jobs list ---- */
var RF = { m: { q: "", tab: "all", src: [] }, d: { q: "", tab: "all", src: [] } };
var RF_TABS = {
  m: [
    ["all", "All"],
    ["finetuned", "Fine-tuned"],
    ["full", "Full models"],
    ["downloaded", "Downloaded"],
    ["added", "Added"],
    ["shared", "Shared"],
  ],
  d: [
    ["all", "All"],
    ["tokenized", "Tokenized"],
    ["raw", "Raw"],
  ],
};
var RF_SRC = {
  m: [
    ["trained", "Trained"],
    ["huggingface", "Hugging Face"],
    ["merged", "Full model"],
    ["folder", "Added folder"],
    ["upload", "Uploaded"],
  ],
  d: [
    ["huggingface", "Hugging Face"],
    ["upload", "Uploaded"],
    ["folder", "Folder"],
    ["cleaned", "Cleaned"],
  ],
};
function rfHit(k, text, tab, src) {
  var f = RF[k];
  return (
    (f.tab === "all" || f.tab === tab) &&
    (!f.src.length || f.src.indexOf(src) >= 0) &&
    (!f.q || String(text).toLowerCase().indexOf(f.q.toLowerCase()) >= 0)
  );
}
function rfTabs(k, counts) {
  var f = RF[k];
  $("#" + k + "tabs").innerHTML = RF_TABS[k]
    .map(function (t) {
      return (
        '<button role="tab" data-ft="' +
        k +
        ":" +
        t[0] +
        '" aria-selected="' +
        (f.tab === t[0]) +
        '" class="' +
        (f.tab === t[0] ? "on" : "") +
        '">' +
        t[1] +
        '<span class="n">' +
        (counts[t[0]] || 0) +
        "</span></button>"
      );
    })
    .join("");
  $("#" + k + "src-l").textContent = f.src.length
    ? f.src.length + (f.src.length > 1 ? " sources" : " source")
    : "All sources";
}
function rfPop(k) {
  var f = RF[k];
  return (
    '<div class="pmh">Show these sources</div>' +
    RF_SRC[k]
      .map(function (o) {
        return (
          '<label><input type="checkbox" data-fs="' +
          k +
          ":" +
          o[0] +
          '"' +
          (f.src.indexOf(o[0]) >= 0 ? " checked" : "") +
          ">" +
          esc(o[1]) +
          "</label>"
        );
      })
      .join("") +
    '<hr><button type="button" data-fsclear="' +
    k +
    '">Show all sources</button>'
  );
}
function rfDraw(k) {
  if (k === "m") {
    PG.mt = 0;
    renderModels();
  } else {
    PG.d = 0;
    renderData();
  }
}
document.addEventListener("input", function (e) {
  var k = e.target.getAttribute && e.target.getAttribute("data-fq");
  if (k) {
    RF[k].q = e.target.value;
    rfDraw(k);
  }
});
document.addEventListener("click", function (e) {
  var t = e.target,
    b;
  if ((b = t.closest && t.closest("[data-ft]"))) {
    var a = b.getAttribute("data-ft").split(":");
    RF[a[0]].tab = a[1];
    rfDraw(a[0]);
    return;
  }
  if ((b = t.closest && t.closest("[data-fsrc]"))) {
    popFor === b ? closePop() : openPop(b, rfPop(b.getAttribute("data-fsrc")));
    return;
  }
  if ((b = t.closest && t.closest("[data-fsclear]"))) {
    var k = b.getAttribute("data-fsclear");
    RF[k].src = [];
    rfDraw(k);
    closePop();
    return;
  }
});
document.addEventListener("change", function (e) {
  var v = e.target.getAttribute && e.target.getAttribute("data-fs");
  if (!v) return;
  var a = v.split(":"),
    l = RF[a[0]].src,
    i = l.indexOf(a[1]);
  if (e.target.checked && i < 0) l.push(a[1]);
  if (!e.target.checked && i >= 0) l.splice(i, 1);
  rfDraw(a[0]);
});
var MKIND = {
  merged: ["full", "Full model"],
  huggingface: ["downloaded", "Downloaded"],
  folder: ["added", "Added folder"],
  upload: ["added", "Uploaded"],
  shared: ["shared", "Shared"],
};
function mkind(m) {
  return MKIND[m.source] || ["added", "Added folder"];
}
function noteIc(n) {
  return n
    ? ' <span class="noteic" title="' +
        esc(n) +
        '"><svg viewBox="0 0 24 24"><path d="M5 6h14M5 11h14M5 16h9"/></svg></span>'
    : "";
}
function modelDetails(path) {
  var m = ((pathOpts && pathOpts.model_dirs) || [])
    .concat((pathOpts && pathOpts.shared_models) || [])
    .filter(function (x) {
      return x.path === path;
    })[0];
  var from = !m
    ? ""
    : m.source === "merged"
      ? "Full model" + (m.base ? " · from " + m.base : "")
      : m.source === "folder"
        ? "Added folder"
        : m.source === "upload"
          ? "Uploaded"
          : m.source === "shared"
            ? "Shared on this cluster: ready to use, no download needed"
            : "Hugging Face · " + (m.repo || "");
  var acts = [
    xb("", 'data-md="edit" data-p="' + esc(path) + '"', "Edit"),
    xb("x2", 'data-md="remove" data-p="' + esc(path) + '"', "Remove"),
  ].concat(m && m.deletable ? [xb("danger", 'data-md="delete" data-p="' + esc(path) + '"', "Delete files")] : []);
  var o = {
    key: "mdir|" + path,
    sub: "Model folder" + (from ? " · " + from : ""),
    title: m ? m.name : path.split("/").pop(),
    note: m && m.note,
    actions: acts,
  };
  sideOpen(Object.assign({ html: '<div class="muted">Reading the folder…</div>' }, o));
  var mine = function () {
    return RS && RS.key === o.key;
  };
  postLaunch({ kind: "modeldir", action: "details", path: path })
    .then(function (r) {
      if (!mine()) return;
      var d = r.j || {};
      if (!d.ok) {
        $("#rpbody").innerHTML = '<div class="note-card">' + esc(d.error || "Could not read the folder.") + "</div>";
        return;
      }
      var num = function (x) {
        return x == null || x === "" ? null : Number(x).toLocaleString();
      };
      var rows = [
        ["Architecture", esc(d.architecture || "–")],
        ["Kind", d.multimodal ? "multimodal (images, video or audio with text)" : "language model"],
        ["Parameters", d.params_b != null ? "about " + d.params_b + " billion" : null],
        ["Precision", esc(d.dtype || "")],
        ["Context length", num(d.context) ? num(d.context) + " tokens" : null],
        ["Layers", num(d.layers)],
        ["Hidden size", num(d.hidden)],
        ["Experts", num(d.experts)],
        ["Vocabulary", num(d.vocab) ? num(d.vocab) + " tokens" : null],
        ["Licence", esc(d.license || "")],
        [
          "Files",
          d.files +
            " (" +
            d.weight_files +
            " weight file" +
            (d.weight_files === 1 ? "" : "s") +
            "), " +
            formatBytes(d.bytes),
        ],
        ["Folder", '<span class="mono" style="word-break:break-all">' + esc(d.path) + "</span>"],
      ];
      var h = analysisCard(
        "What it holds",
        "<table>" +
          rows
            .filter(function (x) {
              return x[1];
            })
            .map(function (x) {
              return kv(x[0], x[1]);
            })
            .join("") +
          "</table>",
      );
      if (d.merged)
        h += analysisCard(
          "Saved as full model",
          "<table>" +
            kv("Base model", '<span class="mono" style="word-break:break-all">' + esc(d.merged.base) + "</span>") +
            kv("Adapter", '<span class="mono" style="word-break:break-all">' + esc(d.merged.adapter) + "</span>") +
            (d.merged.rank
              ? kv("LoRA rank", esc(d.merged.rank) + (d.merged.alpha ? " (alpha " + esc(d.merged.alpha) + ")" : ""))
              : "") +
            "</table>",
        );
      $("#rpbody").innerHTML = h;
    })
    .catch(function () {
      if (mine()) $("#rpbody").innerHTML = '<div class="note-card">The page could not reach the hub.</div>';
    });
}
