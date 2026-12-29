/* ---- chat with a tuned model ---- */
var chat = {
  job: null,
  open: false,
  messages: [],
  busy: false,
  ctrls: [],
  mode: "tuned",
  media: [],
  pending: [],
  with: {},
  autoWith: {},
  cmpPick: "",
  withHtml: null,
};
function serverLabel(j) {
  return (j.serve.model || j.name) + (j.serve.adapter ? " + " + j.serve.adapter : "") + " · #" + j.id;
}
function stopAll() {
  chat.ctrls.forEach(function (c) {
    c.abort();
  });
  chat.ctrls = [];
}
var MEDIA_LIMIT = { image: 12, audio: 25, video: 48, text: 4 },
  MEDIA_TOTAL = 56, // MB, as the chat server checks them
  CHARS_PER_TOKEN = 4, // about this many characters per token, as the chat server counts them
  TEXT_FILE =
    /\.(txt|md|markdown|csv|tsv|json|jsonl|log|py|js|ts|c|h|cpp|java|go|rs|sh|ya?ml|toml|xml|html|css|sql|tex|rst|ini|cfg)$/i;
function mediaKind(f) {
  var t = (f.type || "").split("/")[0];
  if (t === "image" || t === "video" || t === "audio") return t;
  return t === "text" || f.type === "application/json" || TEXT_FILE.test(f.name) ? "text" : "";
}
function aboutTokens(chars) {
  return Math.ceil(chars / CHARS_PER_TOKEN);
}
function textRoom() {
  /* characters of text the served model reads in one conversation; 0 when its context length is not known */
  var j = chat.job && chat.job.serve;
  return j && j.context ? j.context * CHARS_PER_TOKEN : 0;
}
function attachLabel(a) {
  if (a.kind !== "text") return esc(a.kind) + ": " + esc(a.name);
  return esc(a.name) + " · about " + aboutTokens(a.data.length).toLocaleString() + " tokens";
}
function renderAttached() {
  var box = $("#chat-files");
  box.hidden = !chat.pending.length;
  box.innerHTML = chat.pending
    .map(function (a, i) {
      return (
        '<span class="att">' +
        (a.kind === "image" ? '<img src="' + esc(a.data) + '" alt="">' : "") +
        attachLabel(a) +
        ' <button type="button" data-rm="' +
        i +
        '" aria-label="Remove">&times;</button></span>'
      );
    })
    .join("");
}
function fileProblem(f, kind, total) {
  /* why a file cannot be attached, or "" */
  if (!kind || (kind !== "text" && chat.media.indexOf(kind) < 0))
    return f.name + ": this model reads " + ["text files"].concat(chat.media).join(", ");
  if (f.size > MEDIA_LIMIT[kind] * 1048576) return f.name + " is larger than " + MEDIA_LIMIT[kind] + " MB";
  if (total > MEDIA_TOTAL * 1048576) return "the files add up to more than " + MEDIA_TOTAL + " MB";
  return "";
}
function readFile(f, kind) {
  return new Promise(function (ok) {
    var r = new FileReader();
    r.onload = function () {
      ok({ kind: kind, name: f.name, size: f.size, data: r.result });
    };
    r.onerror = function () {
      ok(null);
    };
    if (kind === "text") r.readAsText(f);
    else r.readAsDataURL(f);
  });
}
function pendingText() {
  return chat.pending.reduce(function (sum, a) {
    return sum + (a.kind === "text" ? a.data.length : 0);
  }, 0);
}
function tooLongNote(a) {
  /* a text file that does not fit in what the model reads, with the numbers */
  var room = textRoom();
  if (!room || a.kind !== "text" || pendingText() + a.data.length <= room) return "";
  return (
    a.name +
    " is about " +
    aboutTokens(a.data.length).toLocaleString() +
    " tokens; this model reads about " +
    aboutTokens(room).toLocaleString() +
    " tokens in one conversation"
  );
}
function attachFiles(files) {
  var total = chat.pending.reduce(function (s, a) {
      return s + a.size;
    }, 0),
    errs = [];
  var reads = Array.prototype.map
    .call(files, function (f) {
      var kind = mediaKind(f),
        problem = fileProblem(f, kind, (total += f.size));
      if (problem) errs.push(problem);
      return problem ? null : readFile(f, kind);
    })
    .filter(Boolean);
  Promise.all(reads).then(function (got) {
    got.forEach(function (a) {
      var note = a ? tooLongNote(a) : "";
      if (note) errs.push(note);
      else if (a) chat.pending.push(a);
    });
    renderAttached();
    if (errs.length) toast(errs.join(". "));
  });
}
function withTextFiles(text, files) {
  /* the question with each attached text file put in front of it, named */
  var docs = files.filter(function (a) {
    return a.kind === "text";
  });
  return (
    docs
      .map(function (a) {
        return "File " + a.name + ":\n" + a.data + "\n\n";
      })
      .join("") + text
  );
}
function chatJobs() {
  return serveJobs().filter(function (j) {
    return !j.share;
  });
} /* a model shared with API keys is used through the gateway, not here */
function shareLink(cls) {
  return '<button type="button" class="' + cls + '" data-toaccess="1">API access' + ic("ext") + "</button>";
}
document.addEventListener("click", function (e) {
  if (e.target.closest && e.target.closest("[data-toaccess]")) go("access");
});
function serveJobs() {
  return (state.jobs || []).filter(function (j) {
    return j.kind === "serve" && (j.state === "RUNNING" || j.state === "COMPLETING");
  });
}
function copyCmd(text, btn) {
  var done = function () {
    var o = btn.textContent;
    btn.textContent = "Copied";
    setTimeout(function () {
      btn.textContent = o;
    }, 1500);
  };
  (navigator.clipboard ? navigator.clipboard.writeText(text) : Promise.reject()).then(done).catch(function () {
    window.prompt("Copy this command:", text);
  });
}
/* the Inference page under the chat: endpoints of the last day, and the models that can be deployed now */
var ENGINES = { vllm: "vLLM", ray: "Ray Serve", transformers: "Transformers" };
var DPF = { q: "", tab: "all" },
  RDF = { q: "", tab: "all" };
document.addEventListener("input", function (e) {
  if (e.target.id === "depq") {
    DPF.q = e.target.value;
    PG.dep = 0;
    renderDeploy();
  } else if (e.target.id === "readyq") {
    RDF.q = e.target.value;
    PG.ready = 0;
    renderDeploy();
  }
});
document.addEventListener("click", function (e) {
  var b = e.target.closest && e.target.closest("#deptabs [data-dept],#readytabs [data-rdyt]");
  if (!b) return;
  if (b.hasAttribute("data-dept")) {
    DPF.tab = b.getAttribute("data-dept");
    PG.dep = 0;
  } else {
    RDF.tab = b.getAttribute("data-rdyt");
    PG.ready = 0;
  }
  renderDeploy();
});
function renderDeploy() {
  var eps = jrows()
    .filter(function (r) {
      return r.k === "serve";
    })
    .map(function (r) {
      return r.st === "serving" && !(r.j.serve && r.j.serve.ready) ? Object.assign({}, r, { st: "running" }) : r;
    })
    .sort(function (a, b) {
      return b.id - a.id;
    }); /* up, but still loading its model */
  $("#depsec").hidden = !eps.length;
  var dc = { all: eps.length };
  eps.forEach(function (r) {
    dc[r.st] = (dc[r.st] || 0) + 1;
  });
  $("#deptabs").innerHTML = [
    ["all", "All"],
    ["serving", "Serving"],
    ["running", "Loading"],
    ["queued", "Queued"],
    ["completed", "Completed"],
    ["failed", "Failed"],
    ["cancelled", "Cancelled"],
  ]
    .filter(function (t) {
      return t[0] === "all" || dc[t[0]];
    })
    .map(function (t) {
      return (
        '<button role="tab" data-dept="' +
        t[0] +
        '" aria-selected="' +
        (DPF.tab === t[0]) +
        '" class="' +
        (DPF.tab === t[0] ? "on" : "") +
        '">' +
        t[1] +
        '<span class="n">' +
        (dc[t[0]] || 0) +
        "</span></button>"
      );
    })
    .join("");
  var dq = DPF.q.toLowerCase();
  eps = eps.filter(function (r) {
    var sv = (r.j && r.j.serve) || {};
    return (
      (DPF.tab === "all" || r.st === DPF.tab) &&
      (!dq ||
        (String(sv.model || "") + " " + ((r.run && r.run.name) || r.name) + " " + r.id).toLowerCase().indexOf(dq) >= 0)
    );
  });
  if (!eps.length && dc.all)
    $("#deprows").innerHTML = emptyRow(6, "No endpoints match", "Clear the filter to see all of them.");
  else
    $("#deprows").innerHTML = pageOf("dep", eps)
      .map(function (r) {
        var sv = (r.j && r.j.serve) || {};
        var model = sv.model || (r.run && r.run.name) || r.name;
        var t =
          r.secs != null ? (r.ended || r.st === "queued" ? hms(r.secs) : liveHms(r.secs, r.j && r.j.limit_s)) : "–";
        return (
          '<tr data-dep="' +
          r.id +
          '"><td>' +
          (r.st === "running" ? '<span class="st">' + stIcon("queued") + "Loading</span>" : stTag(r.st)) +
          '</td><td><b style="font-weight:500">' +
          esc(String(model).split("/").filter(Boolean).pop() || model) +
          "</b>" +
          (r.st === "serving" && !(r.j && r.j.share)
            ? " " +
              ti(
                "Only you use this one, in the chat window. Share it under API access to see its traffic on Monitoring and add copies.",
              )
            : "") +
          (sv.adapter || sv.engine || (r.j && r.j.share)
            ? '<span class="sb">' +
              esc(
                [sv.adapter, ENGINES[sv.engine] || sv.engine, r.j && r.j.share ? "API keys: " + r.j.share : ""]
                  .filter(Boolean)
                  .join(" · "),
              ) +
              "</span>"
            : "") +
          '</td><td class="muted">' +
          esc((r.part || "") + (r.nodes ? " · " + r.nodes + (r.nodes > 1 ? " nodes" : " node") : "")) +
          '</td><td class="num">' +
          t +
          "</td>" +
          jidCell(r.id) +
          '<td class="dact">' +
          rowActs(
            (r.st !== "serving"
              ? []
              : r.j.share
                ? [riaBtn("key", "API access", 'data-toaccess="1"')]
                : [riaBtn("chat", "Open chat", 'data-chat="' + r.id + '"')]
            ).concat([riaBtn("eye", "Open the job", 'data-depopen="1"')]),
            "dep|" + r.id,
            /failed|cancelled|completed/.test(r.st)
              ? [
                  '<button class="btn small" type="button" data-restart="' +
                    r.id +
                    '" title="Start the same endpoint again: same model, settings, partition and time limit.">Restart</button>',
                ]
              : [],
          ) +
          "</td></tr>"
        );
      })
      .join("");
  var ready = [];
  (regModels || []).forEach(function (m) {
    (m.refs || []).forEach(function (v) {
      ready.push({
        t: Number(v.created || 0) / 1000 || 0,
        name: m.name,
        k: "adapter",
        n: m.name + " " + (v.run_name || ""),
        h:
          '<tr data-side="model|' +
          esc(m.name) +
          "|" +
          esc(v.version) +
          '"><td><b style="font-weight:500">' +
          esc(m.name) +
          '</b> <span class="muted">v' +
          esc(v.version) +
          '</span></td><td class="muted">Trained' +
          (v.run_name ? " in " + esc(v.run_name) : "") +
          (v.eval_loss ? " · eval loss " + esc(v.eval_loss) : "") +
          '</td><td class="muted">–</td><td class="dact">' +
          rowActs(
            [
              riaBtn("eye", "Open details", 'data-ropen="1"'),
              riaBtn("deploy", "Start inference", 'data-open="serve" data-run="' + esc(v.run_id) + '"'),
            ],
            "",
            [],
          ) +
          "</td></tr>",
      });
    });
  });
  ((pathOpts && pathOpts.model_dirs) || []).forEach(function (m) {
    ready.push({
      t: m.date || 0,
      name: m.name,
      k: m.source === "merged" ? "full" : m.source === "folder" || m.source === "upload" ? "added" : "downloaded",
      n: m.name + " " + (m.base || "") + " " + (m.repo || ""),
      h:
        '<tr data-side="mdir|' +
        esc(m.path) +
        '"><td><b style="font-weight:500">' +
        esc(m.name) +
        '</b></td><td class="muted">' +
        (m.source === "merged"
          ? "Full model" + (m.base ? " from " + esc(m.base) : "")
          : m.source === "folder"
            ? "Added folder"
            : m.source === "upload"
              ? "Uploaded"
              : "Hugging Face · " + esc(m.repo || "")) +
        '</td><td class="muted">' +
        (m.date ? ago(m.date) : "–") +
        '</td><td class="dact">' +
        rowActs(
          [
            riaBtn("eye", "Open details", 'data-ropen="1"'),
            riaBtn("deploy", "Start inference", 'data-dep-path="' + esc(m.path) + '"'),
          ],
          "",
          [],
        ) +
        "</td></tr>",
    });
  });
  $("#readysec").hidden = !ready.length;
  var rc = { all: ready.length };
  ready.forEach(function (x) {
    rc[x.k] = (rc[x.k] || 0) + 1;
  });
  $("#readytabs").innerHTML = [
    ["all", "All"],
    ["adapter", "Trained adapters"],
    ["full", "Full models"],
    ["downloaded", "Downloaded"],
    ["added", "Added"],
  ]
    .filter(function (t) {
      return t[0] === "all" || rc[t[0]];
    })
    .map(function (t) {
      return (
        '<button role="tab" data-rdyt="' +
        t[0] +
        '" aria-selected="' +
        (RDF.tab === t[0]) +
        '" class="' +
        (RDF.tab === t[0] ? "on" : "") +
        '">' +
        t[1] +
        '<span class="n">' +
        (rc[t[0]] || 0) +
        "</span></button>"
      );
    })
    .join("");
  var rq = RDF.q.toLowerCase();
  ready = ready.filter(function (x) {
    return (RDF.tab === "all" || x.k === RDF.tab) && (!rq || x.n.toLowerCase().indexOf(rq) >= 0);
  });
  if (!ready.length && rc.all) {
    $("#readyrows").innerHTML = emptyRow(4, "No models match", "Clear the filter to see all of them.");
    return;
  }
  $("#readyrows").innerHTML = pageOf("ready", ready)
    .map(function (x) {
      return x.h;
    })
    .join("");
  sideMark();
}
document.addEventListener("click", function (e) {
  var t = e.target,
    b;
  if (!t.closest) return;
  if ((b = t.closest("#readyrows [data-open]"))) {
    launchForm.hours = "";
    openStart("serve", b.getAttribute("data-run"));
    return;
  }
  if ((b = t.closest("#readyrows [data-dep-path]"))) {
    launchForm.hours = "";
    launchForm.pick = "m:" + b.getAttribute("data-dep-path");
    launchForm.run = null;
    openStart("serve");
    return;
  }
  if (
    t.closest(
      "#deprows [data-chat],#deprows [data-toaccess],#deprows [data-restart],#deprows [data-jcp],#deprows summary,#deprows details",
    ) &&
    !t.closest("[data-depopen]")
  )
    return;
  if ((b = t.closest("#deprows tr[data-dep]"))) {
    go("home");
    jselect(Number(b.getAttribute("data-dep")));
  }
});
