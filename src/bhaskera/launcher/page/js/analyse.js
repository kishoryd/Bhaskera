/* ---- analyse a saved model or a data version ---- */
function kv(k, v) {
  return (
    '<tr><td class="muted" style="padding:4px 14px 4px 0;white-space:nowrap">' + esc(k) + "</td><td>" + v + "</td></tr>"
  );
}
function analysisCard(title, body) {
  return '<div class="dlcard"><b>' + esc(title) + '</b><div style="margin-top:6px">' + body + "</div></div>";
}
function findRun(id) {
  return ((state && state.runs) || []).filter(function (r) {
    return r.run_id === id;
  })[0];
}
function findData(name, ver) {
  var d = ((pathOpts && pathOpts.datasets) || []).filter(function (x) {
    return x.name === name;
  })[0];
  if (!d) return null;
  var v = d.versions.filter(function (x) {
    return String(x.version) === String(ver);
  })[0];
  return v ? { d: d, v: v } : null;
}
function runLink(r) {
  return PROXY && !(state.portal && state.portal.mlflow)
    ? esc(r.name)
    : '<a href="' + esc(runUrl(r)) + '" target="_blank" rel="noopener">' + esc(r.name) + "</a>";
}
document.addEventListener("click", function (e) {
  var b = e.target.closest && e.target.closest("[data-rv=remove]");
  if (!b) return;
  if (b.getAttribute("data-sure") !== "1") {
    b.setAttribute("data-sure", "1");
    b.textContent = "Sure? Remove";
    setTimeout(function () {
      if (b.isConnected) {
        b.removeAttribute("data-sure");
        b.textContent = "Remove";
      }
    }, 4000);
    return;
  }
  var n = b.getAttribute("data-n"),
    v = b.getAttribute("data-v");
  postLaunch({ kind: "regmodel", action: "remove", name: n, version: v }).then(function (r) {
    if (r.j && r.j.ok) {
      toast("Removed " + n + " v" + v + " from the list. MLflow keeps the version and its files.");
      sideClose();
      regModels = (regModels || [])
        .map(function (m) {
          return m.name !== n
            ? m
            : Object.assign({}, m, {
                refs: (m.refs || []).filter(function (x) {
                  return String(x.version) !== v;
                }),
              });
        })
        .filter(function (m) {
          return (m.refs || []).length;
        });
      renderDeploy();
      loadModels();
    } else toast((r.j && r.j.error) || "Could not remove that.");
  });
});
function analyseModel(name, ver, keep) {
  var m = (regModels || []).filter(function (x) {
    return x.name === name;
  })[0];
  if (!m) return;
  var refs = (m.refs || []).slice(),
    ref = refs.filter(function (x) {
      return String(x.version) === String(ver);
    })[0];
  if (!ref) return;
  var r = findRun(ref.run_id),
    h = "";
  var base = (ref.base_model || "").split("/").filter(Boolean).pop();
  var facts =
    kv("Base model", esc(base || "–")) +
    kv(
      "Trained in run",
      r
        ? runLink(r)
        : '<span class="mono">' +
            esc(String(ref.run_id).slice(0, 12)) +
            '</span> <span class="muted">(not in this store)</span>',
    );
  if (r) {
    facts +=
      kv("Run state", runBadge(r) + (r.started ? ' <span class="muted">started ' + ago(r.started) + "</span>" : "")) +
      kv("Training time", r.duration_s != null ? dur(r.duration_s) : "–") +
      (r.group ? kv("Group", esc(r.group)) : "") +
      (r.job ? kv("Slurm job", '<span class="mono">#' + esc(r.job) + "</span>") : "");
    h += analysisCard("How it was made", "<table>" + facts + "</table>");
    var mt =
      kv("Final training loss", formatNumber(r.loss, 3)) +
      kv("Best eval loss", formatNumber(r.eval_loss, 3)) +
      (r.eval_acc != null ? kv("Eval accuracy", formatNumber(100 * r.eval_acc, 1) + " %") : "") +
      (r.mfu != null ? kv("GPU use (MFU)", formatNumber(r.mfu, 1) + " %") : "") +
      (r.energy_kwh != null
        ? kv(
            "GPU energy",
            formatEnergy(r.energy_kwh) +
              (r.avg_kw != null
                ? ' <span class="muted">at ' + formatNumber(r.avg_kw, 2) + " kW on average</span>"
                : ""),
          )
        : "");
    h += analysisCard("Results during training", "<table>" + mt + "</table>");
    var sc = r.lm_scores || {},
      keys = Object.keys(sc);
    h += analysisCard(
      "Benchmarks",
      keys.length
        ? '<table><thead><tr><th style="text-align:left">Test</th><th class="num">Base</th><th class="num">This model</th><th class="num">Change</th></tr></thead><tbody>' +
            keys
              .map(function (k) {
                var b = sc[k].base,
                  t = sc[k].tuned,
                  dl = b != null && t != null ? t - b : null;
                return (
                  "<tr><td>" +
                  esc(k.replace(/_/g, " ")) +
                  '</td><td class="num">' +
                  (b != null ? formatNumber(100 * b, 1) : "–") +
                  '</td><td class="num">' +
                  (t != null ? formatNumber(100 * t, 1) : "–") +
                  '</td><td class="num"' +
                  (dl != null
                    ? ' style="color:var(--' + (dl > 0.005 ? "ok" : dl < -0.005 ? "bad" : "muted") + ')"'
                    : "") +
                  ">" +
                  (dl != null ? (dl >= 0 ? "+" : "") + formatNumber(100 * dl, 1) : "–") +
                  "</td></tr>"
                );
              })
              .join("") +
            "</tbody></table>"
        : '<span class="muted">Not benchmarked yet. Use Benchmark on the row to test it against its base model.</span>',
    );
    var dsr = r.dataset
      ? "<b>" +
        esc(r.dataset.name) +
        " v" +
        esc(r.dataset.version) +
        "</b> " +
        ' <button class="btn small" data-ana="data" data-n="' +
        esc(r.dataset.name) +
        '" data-v="' +
        esc(r.dataset.version) +
        '" type="button" style="margin-left:8px">Analyse this data</button>'
      : '<span class="muted">This run did not record a registered dataset.</span>';
    h += analysisCard("Trained on", dsr);
  } else h += analysisCard("How it was made", "<table>" + facts + "</table>");
  var others = refs.filter(function (x) {
    return String(x.version) !== String(ref.version);
  });
  if (others.length)
    h += analysisCard(
      "Other versions of " + name,
      '<table><thead><tr><th style="text-align:left">Version</th><th style="text-align:left">Aliases</th><th class="num">Eval loss</th><th></th></tr></thead><tbody>' +
        others
          .map(function (x) {
            return (
              "<tr><td>v" +
              esc(x.version) +
              "</td><td>" +
              (x.aliases || [])
                .map(function (a) {
                  return '<span class="chip">' + esc(a) + "</span>";
                })
                .join(" ") +
              '</td><td class="num">' +
              esc(x.eval_loss || "–") +
              '</td><td><button class="btn small" data-ana="model" data-n="' +
              esc(name) +
              '" data-v="' +
              esc(x.version) +
              '" type="button">Details</button></td></tr>'
            );
          })
          .join("") +
        "</tbody></table>",
    );
  var acts = [],
    full = ((pathOpts && pathOpts.model_dirs) || []).filter(function (d) {
      return d.source === "merged" && d.run === ref.run_id;
    });
  if (full.length)
    h =
      analysisCard(
        "Saved as full model",
        "<table>" +
          full
            .map(function (d) {
              return kv(d.name, '<span class="mono" style="word-break:break-all">' + esc(d.path) + "</span>");
            })
            .join("") +
          "</table>",
      ) + h;
  if (r && r.has_model) {
    acts.push(
      xb("", 'data-start="serve" data-run="' + esc(ref.run_id) + '"', "Chat"),
      xb("x2", 'data-start="eval" data-run="' + esc(ref.run_id) + '"', "Benchmark"),
    );
  }
  if (r && r.has_model && (r.eval_loss != null || (r.lm_scores && Object.keys(r.lm_scores).length)))
    acts.push(
      xb("x2", 'data-start="tools" data-tool="export" data-run="' + esc(ref.run_id) + '"', "Save as full model"),
    );
  acts.push(
    xb(
      "danger",
      'data-rv="remove" data-n="' +
        esc(name) +
        '" data-v="' +
        esc(ref.version) +
        '" title="Take this version off the list. MLflow keeps it and its adapter files."',
      "Remove",
    ),
  );
  sideOpen({
    key: "model|" + name + "|" + ref.version,
    sub: "Trained model · v" + ref.version,
    title: name,
    tags: (ref.aliases || [])
      .map(function (a) {
        return '<span class="chip">' + esc(a) + "</span>";
      })
      .join(" "),
    note: ref.note,
    html: h,
    actions: acts,
    keep: keep,
  });
}
function analyseData(name, ver, keep) {
  var f = findData(name, ver);
  if (!f) return;
  var v = f.v,
    d = f.d;
  var h = "";
  var src =
    v.source && v.source.type === "huggingface"
      ? "Hugging Face " +
        esc(v.source.repo) +
        (v.source.revision && v.source.revision !== "main" ? " @ " + esc(v.source.revision) : "")
      : v.source && v.source.type === "upload"
        ? "Uploaded from your computer"
        : "Your own files";
  var facts =
    kv(
      "Kind",
      v.kind === "tokenized"
        ? "tokenised"
        : (v.source && v.source.type === "cleaned") || /^Cleaned from /.test(v.note || "")
          ? "cleaned"
          : "raw",
    ) +
    (v.label ? kv("Version name", esc(v.label)) : "") +
    (v.layout ? kv("Layout", esc(v.layout)) : "") +
    (v.rows != null ? kv("Rows", Number(v.rows).toLocaleString()) : "") +
    (v.seq_len ? kv("Sequence length", esc(v.seq_len)) : "") +
    (v.tokenizer ? kv("Tokenizer", esc(v.tokenizer)) : "") +
    kv("Size", formatBytes(v.bytes)) +
    kv("Registered", ago(v.created)) +
    kv("Source", src) +
    kv("Folder", '<span class="mono" style="word-break:break-all">' + esc(v.path || "") + "</span>");
  h += analysisCard("What it holds", "<table>" + facts + "</table>");
  var idx = d.versions.indexOf(v),
    prev = d.versions[idx + 1]; // versions are listed newest first
  if (prev) {
    var dr = v.rows != null && prev.rows != null ? v.rows - prev.rows : null,
      db = v.bytes != null && prev.bytes != null ? v.bytes - prev.bytes : null;
    h += analysisCard(
      "Compared with v" + esc(prev.version),
      "<table>" +
        (dr != null ? kv("Rows", (dr >= 0 ? "+" : "") + dr.toLocaleString()) : "") +
        (db != null ? kv("Size", (db >= 0 ? "+" : "-") + formatBytes(Math.abs(db))) : "") +
        kv("Registered", ago(prev.created) + " (previous)") +
        "</table>",
    );
  }
  var runs = ((state && state.runs) || []).filter(function (r) {
    return r.dataset && r.dataset.name === name && String(r.dataset.version) === String(v.version);
  });
  var saved = {};
  (regModels || []).forEach(function (m) {
    (m.refs || []).forEach(function (x) {
      (saved[x.run_id] = saved[x.run_id] || []).push(m.name + " v" + x.version);
    });
  });
  h += analysisCard(
    "Runs that trained on it (" + runs.length + ")",
    runs.length
      ? '<table><thead><tr><th style="text-align:left">Run</th><th style="text-align:left">State</th><th class="num">Eval loss</th><th style="text-align:left">Saved as</th></tr></thead><tbody>' +
          runs
            .map(function (r) {
              return (
                "<tr><td>" +
                runLink(r) +
                "</td><td>" +
                runBadge(r) +
                '</td><td class="num">' +
                formatNumber(r.eval_loss, 3) +
                "</td><td>" +
                ((saved[r.run_id] || [])
                  .map(function (n) {
                    return '<span class="chip">' + esc(n) + "</span>";
                  })
                  .join(" ") || '<span class="muted">–</span>') +
                "</td></tr>"
              );
            })
            .join("") +
          "</tbody></table>"
      : '<span class="muted">No run has recorded this version yet.</span>',
  );
  h += analysisCard(
    "All versions of " + name,
    '<table><thead><tr><th style="text-align:left">Version</th><th class="num">Rows</th><th class="num">Size</th><th style="text-align:left">Registered</th><th></th></tr></thead><tbody>' +
      d.versions
        .map(function (x) {
          return (
            "<tr><td>v" +
            esc(x.version) +
            (x === d.versions[0] ? ' <span class="chip">latest</span>' : "") +
            '</td><td class="num">' +
            (x.rows != null ? Number(x.rows).toLocaleString() : "–") +
            '</td><td class="num">' +
            formatBytes(x.bytes) +
            '</td><td class="muted">' +
            ago(x.created) +
            "</td><td>" +
            (x === v
              ? '<span class="muted">shown</span>'
              : '<button class="btn small" data-ana="data" data-n="' +
                esc(name) +
                '" data-v="' +
                esc(x.version) +
                '" type="button">Details</button>') +
            "</td></tr>"
          );
        })
        .join("") +
      "</tbody></table>",
  );
  sideOpen({
    key: "data|" + name + "|" + v.version,
    sub: "Dataset · v" + v.version + (d.versions[0] === v ? " · latest" : ""),
    title: name + (v.label ? " · " + v.label : ""),
    note: v.note,
    html: h,
    keep: keep,
  });
}
