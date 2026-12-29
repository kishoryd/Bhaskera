/* once, when a shared model that was loading while this page was open can be used */
function sharedReady() {
  var L = (sharedReady.wait = sharedReady.wait || {});
  serveJobs().forEach(function (j) {
    if (!j.share) return;
    if (!(j.serve && j.serve.ready)) L[j.id] = 1;
    else if (L[j.id]) {
      delete L[j.id];
      toast(j.share + " is ready. People with an API key can use it while the gateway runs.");
    }
  });
}
function renderChat() {
  if (!state) return;
  try {
    renderDeploy();
  } catch (e) {}
  sharedReady();
  var sj = chatJobs(),
    shared = serveJobs().filter(function (j) {
      return j.share;
    }),
    ready = sj.filter(function (j) {
      return j.serve && j.serve.ready;
    }),
    queued = (state.jobs || []).filter(function (j) {
      return j.kind === "serve" && j.state === "PENDING" && !j.share;
    });
  var info = $("#chat-info"),
    live = $("#chat-live");
  if (!ready.length) {
    chat.open = false;
    live.hidden = true;
    info.hidden = false;
    chat.loading = chat.loading || {};
    sj.forEach(function (j) {
      chat.loading[j.id] = true;
    });
    setHtml(
      info,
      '<div class="dth"><h2>Chat</h2><span>Ask one or more models a question</span></div><div class="xempty">' +
        (sj.length
          ? "<b>Loading " +
            esc(sj.map(jobLabel).join(", ")) +
            "</b>Job #" +
            esc(
              sj
                .map(function (j) {
                  return j.id;
                })
                .join(", #"),
            ) +
            ". Loading takes a few minutes. Then an Open chat button appears here."
          : queued.length
            ? "<b>Waiting in the queue: " +
              esc(queued.map(jobLabel).join(", ")) +
              "</b>Job #" +
              esc(
                queued
                  .map(function (j) {
                    return j.id;
                  })
                  .join(", #"),
              ) +
              ". Slurm starts it when nodes are free; then the model loads and an Open chat button appears here."
            : shared.length
              ? "<b>" +
                esc(
                  shared
                    .map(function (j) {
                      return j.share;
                    })
                    .filter(function (n, i, a) {
                      return a.indexOf(n) === i;
                    })
                    .join(", "),
                ) +
                ' is shared with API keys</b>People and programs use it through the gateway. To chat here, start a model with Chat on this dashboard.<div class="actions" style="justify-content:flex-start;margin-top:12px">' +
                shareLink("btn small") +
                "</div>"
              : "<b>No endpoint is running</b>Use Start inference to load a model.") +
        "</div>",
    );
    renderDeploy();
    return;
  }
  var cur =
    ready.filter(function (j) {
      return j.id === chat.job;
    })[0] || ready[0];
  chat.job = cur.id;
  if (chat.loading)
    ready.forEach(function (j) {
      if (!chat.loading[j.id]) return;
      delete chat.loading[j.id];
      if (XCUR !== "inference" || chat.open)
        toast(modelOf(j) + " is ready. Choose Open chat on the Inference page to use it.");
    });
  info.hidden = chat.open;
  live.hidden = !chat.open;
  if (!chat.open) {
    /* the chat opens when it is asked for, never by itself */
    setHtml(
      info,
      '<div class="dth"><h2>Chat</h2><span>Ask one or more models a question</span></div><div class="xempty"><b>' +
        esc(ready.map(modelOf).join(", ")) +
        (ready.length > 1 ? " are" : " is") +
        " ready</b>Job #" +
        esc(
          ready
            .map(function (j) {
              return j.id;
            })
            .join(", #"),
        ) +
        '<div class="actions" style="justify-content:flex-start;margin-top:12px"><button type="button" class="btn small primary" data-chat="' +
        esc(cur.id) +
        '">Open chat</button></div></div>',
    );
    return;
  }
  loadCompareOpts();
  $("#chat-model").textContent = cur.serve.model || cur.name;
  $("#chat-adapter").textContent = cur.serve.adapter ? "with " + cur.serve.adapter : "without an adapter";
  setHtml($("#chat-stats"), chatStats(cur));
  chat.media = (cur.serve.modalities || []).filter(function (m) {
    return m !== "text";
  });
  $("#chat-thinkrow").hidden = !cur.serve.thinking;
  $("#chat-file").accept = ["text/*", ".md,.csv,.tsv,.json,.jsonl,.log,.py,.yaml,.yml,.toml,.tex"]
    .concat(
      chat.media.map(function (m) {
        return m + "/*";
      }),
    )
    .join(",");
  var kept = chat.pending.filter(function (a) {
    return a.kind === "text" || chat.media.indexOf(a.kind) >= 0;
  });
  if (kept.length !== chat.pending.length) {
    chat.pending = kept;
    renderAttached();
  }
  var others = ready.filter(function (j) {
      return j.id !== cur.id;
    }),
    okIds = {};
  others.forEach(function (j) {
    okIds[j.id] = 1;
  });
  Object.keys(chat.with).forEach(function (id) {
    if (!okIds[id]) delete chat.with[id];
  });
  others.forEach(function (j) {
    if (chat.autoWith[j.id] && chat.with[j.id] === undefined) chat.with[j.id] = true;
  }); /* one started from here joins the comparison */
  var wl =
    sj
      .map(function (j) {
        var on = j.id === cur.id,
          up = j.serve && j.serve.ready;
        var name = up
          ? String(j.serve.model || j.name)
              .split("/")
              .filter(Boolean)
              .pop()
          : jobLabel(j);
        var sub = up ? [j.serve.adapter, "#" + j.id].filter(Boolean).join(" · ") : "Loading · #" + j.id;
        return (
          '<div class="epi' +
          (on ? " on" : "") +
          '"><button type="button" data-ep="' +
          esc(j.id) +
          '"' +
          (on ? ' aria-current="true"' : "") +
          (up ? "" : " disabled") +
          ' title="' +
          esc(name + " · " + sub) +
          '"><b>' +
          esc(name) +
          "</b><span>" +
          esc(sub) +
          "</span></button>" +
          (up && !on
            ? '<label title="Send each question to this one too"><input type="checkbox" data-with="' +
              esc(j.id) +
              '"' +
              (chat.with[j.id] ? " checked" : "") +
              ">Compare</label>"
            : "") +
          "</div>"
        );
      })
      .join("") + compareStarter();
  if (wl !== chat.withHtml && document.activeElement !== $("#chat-cmpsel")) {
    chat.withHtml = wl;
    $("#chat-withlist").innerHTML = wl;
  } /* a list being picked from stays open */
  var hasAdapter = !!cur.serve.adapter;
  $("#chat-mode").hidden = !hasAdapter; /* a base model alone has nothing to switch between */
  if (!hasAdapter) setMode("tuned");
}
function chatStats(j) {
  /* one line of live numbers from the server */
  var m = (j.serve && j.serve.metrics) || {},
    left = j.limit_s && j.elapsed_s != null ? Math.max(0, j.limit_s - j.elapsed_s) : null,
    out = [];
  var sec = function (v) {
      return (v < 10 ? v.toFixed(1) : Math.round(v)) + " s";
    },
    add = function (k, v) {
      out.push("<div><dt>" + k + "</dt><dd>" + esc(v) + "</dd></div>");
    };
  if (j.serve && j.serve.engine) add("Engine", ENGINES[j.serve.engine] || j.serve.engine);
  if (m.requests != null) add("Requests", m.requests);
  if (m.avg_first_token_s != null) add("First token", sec(m.avg_first_token_s));
  if (m.tokens_per_s != null) add("Speed", m.tokens_per_s + " tokens/s");
  if (m.errors) add("Errors", m.errors);
  if (left != null) {
    var h = Math.floor(left / 3600),
      mi = Math.floor((left % 3600) / 60);
    add("Time left", (h ? h + " h " : "") + mi + " min");
  }
  return out.join("");
}
var compareOpts = null; /* what can be started to compare: the shared base models and your trained runs */
function compareStarter() {
  if (!compareOpts) return '<div class="pstart"><div class="sub">Loading the models you can start …</div></div>';
  var cat = compareOpts.model_catalog || [],
    rs = compareOpts.runs || [];
  if (!cat.length && !rs.length) return "";
  var opt = function (v, l) {
    return '<option value="' + esc(v) + '"' + (chat.cmpPick === v ? " selected" : "") + ">" + esc(l) + "</option>";
  };
  var starting = Object.keys(chat.autoWith).filter(function (id) {
    return !(state.jobs || []).some(function (j) {
      return j.id === id && j.serve && j.serve.ready;
    });
  });
  return (
    '<div class="pstart"><div class="sub">Start another model</div><select id="chat-cmpsel" aria-label="Model to start">' +
    (rs.length
      ? '<optgroup label="Your trained runs">' +
        rs
          .map(function (r) {
            return opt("run:" + r.run_id, r.name || r.run_id);
          })
          .join("") +
        "</optgroup>"
      : "") +
    (cat.length
      ? '<optgroup label="Shared base models">' +
        cat
          .map(function (m) {
            return opt("model:" + m.path, (m.path || "").split("/").filter(Boolean).pop());
          })
          .join("") +
        "</optgroup>"
      : "") +
    '</select><button class="btn small" id="chat-cmpgo" type="button">Start</button>' +
    (starting.length
      ? '<div class="sub">Starting: job #' +
        starting.map(esc).join(", #") +
        ". It joins the comparison when its model is loaded.</div>"
      : "") +
    "</div>"
  );
}
function loadCompareOpts() {
  if (compareOpts) return;
  api("api/launch", { headers: { "X-Requested-With": "bhaskera" } })
    .then(function (r) {
      compareOpts = r.j || {};
      chat.withHtml = null;
      renderChat();
    })
    .catch(function () {});
}
function startCompare() {
  var v = $("#chat-cmpsel") && $("#chat-cmpsel").value;
  if (!v) return;
  var f = { action: "start", kind: "serve", hours: "2" };
  if (v.indexOf("model:") === 0) f.model = v.slice(6);
  else f.run = v.slice(4);
  var btn = $("#chat-cmpgo");
  btn.disabled = true;
  btn.textContent = "Starting …";
  var done = function (job, err) {
    btn.disabled = false;
    btn.textContent = "Start";
    if (job) {
      chat.autoWith[job] = true;
      chat.withHtml = null;
      toast("Endpoint submitted as job #" + job + ". It joins the comparison when its model is loaded.", { ms: 9000 });
      refresh();
    } else toast("Not started: " + (err || "see the Jobs list"), { ms: 9000 });
  };
  /* the same size check as Start inference: the engine, nodes and GPUs this model needs, or no start when nothing here can run it */
  var ask = { kind: "tool", tool: "recommend", serve: true };
  if (f.model) ask.model = f.model;
  else ask.run = f.run;
  postLaunch(ask)
    .then(function (x) {
      var u = x.j && x.j.ok && x.j.data ? x.j.data.use : undefined;
      if (u === null) throw new Error("too large: nothing here can run this model");
      if (u) {
        if (u.engine !== "ray") f.engine = u.engine;
        if (u.nodes > 1) f.nodes = String(u.nodes);
        else if (u.gpus > 1) {
          f.gpus = u.gpus;
          f.tensor_parallel = u.gpus;
        }
        if (u.four_bit) f.four_bit = true;
      }
      return postLaunch(f);
    })
    .then(function (r) {
      var j = r.j || {};
      if (j.error) return done(null, j.error);
      if (j.job) return done(j.job);
      if (!j.pending) return done(null, j.output);
      var tries = 0,
        look = function () {
          api("api/launch?pending=" + encodeURIComponent(j.pending), {
            headers: { "X-Requested-With": "bhaskera" },
          }).then(function (p) {
            var q = p.j || {};
            if (!q.done) {
              if (++tries < 200) setTimeout(look, 1500);
              else done(null, "no answer yet; look under Jobs");
              return;
            }
            done(q.ok && q.job ? q.job : null, (q.output || "").split("\n").filter(Boolean).pop());
          });
        };
      look();
    })
    .catch(function (e) {
      done(null, e && e.message ? e.message : "the page could not reach the hub");
    });
}
function setMode(m) {
  chat.mode = m;
  Array.prototype.forEach.call($("#chat-mode").querySelectorAll("button"), function (b) {
    b.setAttribute("aria-pressed", b.getAttribute("data-m") === m ? "true" : "false");
  });
}
function addUser(text, files) {
  var d = document.createElement("div");
  d.className = "msg user";
  if (files && files.length) {
    var f = document.createElement("div");
    f.className = "files";
    files.forEach(function (a) {
      if (a.kind === "image") {
        var im = document.createElement("img");
        im.src = a.data;
        im.alt = a.name;
        f.appendChild(im);
      } else {
        var s = document.createElement("span");
        s.textContent = a.kind + ": " + a.name;
        f.appendChild(s);
      }
    });
    d.appendChild(f);
  }
  var t = document.createElement("div");
  t.textContent = text;
  d.appendChild(t);
  $("#chat-msgs").appendChild(d);
  return d;
}
function addBot() {
  var d = document.createElement("div");
  d.className = "msg bot";
  $("#chat-msgs").appendChild(d);
  return d;
}
function addPair() {
  var p = document.createElement("div");
  p.className = "pair";
  p.innerHTML =
    '<div class="col tuned"><small>Tuned model</small><div class="txt"></div></div><div class="col base"><small>Base model</small><div class="txt"></div></div>';
  $("#chat-msgs").appendChild(p);
  return [p.querySelector(".tuned .txt"), p.querySelector(".base .txt")];
}
function scrollChat() {
  var m = $("#chat-msgs");
  m.scrollTop = m.scrollHeight;
}
/* true when "Think before answering" is on and this server can keep the thinking apart */
function wantsThinking(id) {
  return (
    $("#chat-think").checked &&
    serveJobs().some(function (j) {
      return j.id === id && j.serve && j.serve.thinking;
    })
  );
}
/* the model's thinking, folded away above the answer; returns the element the answer goes in */
function thoughtBox(el) {
  var box = document.createElement("details"),
    head = document.createElement("summary"),
    body = document.createElement("div"),
    answer = document.createElement("div");
  box.className = "thought";
  head.textContent = "Thinking";
  box.appendChild(head);
  box.appendChild(body);
  el.appendChild(box);
  el.appendChild(answer);
  return { body: body, answer: answer };
}
var CHAT_KEEP = 49; /* the newest messages sent with each question: a long chat goes on, its oldest turns left out */
function streamAnswer(history, useAdapter, el, job) {
  var ctrl = new AbortController();
  chat.ctrls.push(ctrl);
  var text = "",
    out = el,
    thought = null,
    cut = false;
  function finish() {
    if (thought && !text)
      out.textContent =
        "[The model was still thinking when it ran out of room. Turn off Think before answering, or ask again.]";
    else if (cut)
      out.textContent = text + "\n\n[Cut off at the longest answer allowed. Choose a longer answer and ask again.]";
    return text;
  }
  return fetch("api/chat?job=" + encodeURIComponent(job || chat.job), {
    method: "POST",
    signal: ctrl.signal,
    headers: { "Content-Type": "application/json", "X-Requested-With": "bhaskera" },
    body: JSON.stringify({
      messages: history.length > CHAT_KEEP ? history.slice(-CHAT_KEEP) : history,
      stream: true,
      use_adapter: useAdapter,
      max_tokens: parseInt($("#chat-max").value, 10),
      temperature: parseFloat($("#chat-temp").value),
      thinking: wantsThinking(job || chat.job),
    }),
  })
    .then(function (res) {
      if (!res.ok)
        return res.text().then(function (t) {
          var m = t;
          try {
            m = JSON.parse(t).error || t;
          } catch (e) {}
          throw new Error(m);
        });
      var reader = res.body.getReader(),
        dec = new TextDecoder(),
        buf = "";
      function pump() {
        return reader.read().then(function (r) {
          if (r.done) return finish();
          buf += dec.decode(r.value, { stream: true });
          var lines = buf.split("\n");
          buf = lines.pop();
          for (var i = 0; i < lines.length; i++) {
            if (lines[i].indexOf("data: ") !== 0) continue;
            var d = lines[i].slice(6);
            if (d === "[DONE]") return finish();
            var j = JSON.parse(d);
            if (j.error) throw new Error(j.error);
            var delta = (j.choices && j.choices[0] && j.choices[0].delta) || {};
            if (j.choices && j.choices[0] && j.choices[0].finish_reason === "length") cut = true;
            if (delta.reasoning) {
              if (!thought) {
                thought = thoughtBox(el);
                out = thought.answer;
              }
              thought.body.textContent += delta.reasoning;
              scrollChat();
            }
            if (delta.content) {
              text += delta.content;
              if (thought) text = text.replace(/^\s+/, "");
              out.textContent = text;
              scrollChat();
            }
          }
          return pump();
        });
      }
      return pump();
    })
    .catch(function (e) {
      if (e.name !== "AbortError")
        out.textContent = (text ? text + "\n" : "") + "[could not get an answer: " + e.message + "]";
      return text;
    });
}
function ask(text) {
  chat.busy = true;
  $("#chat-send").hidden = true;
  $("#chat-stop").hidden = false;
  var files = chat.pending;
  chat.pending = [];
  renderAttached();
  var media = files.filter(function (a) {
      return a.kind !== "text";
    }),
    full = withTextFiles(text, files);
  var content = media.length
    ? [{ type: "text", text: full }].concat(
        media.map(function (a) {
          return { type: a.kind, data: a.data };
        }),
      )
    : full;
  var history = chat.messages.concat([{ role: "user", content: content }]);
  addUser(text, files);
  var done,
    withIds = Object.keys(chat.with)
      .filter(function (id) {
        return chat.with[id];
      })
      .slice(0, 3);
  if (withIds.length) {
    var byId = {};
    serveJobs().forEach(function (j) {
      byId[j.id] = j;
    });
    var cols = (
      chat.mode === "both"
        ? [
            { job: chat.job, adapter: true },
            { job: chat.job, adapter: false },
          ]
        : [{ job: chat.job, adapter: chat.mode !== "base" }]
    )
      .concat(
        withIds
          .filter(function (id) {
            return byId[id];
          })
          .map(function (id) {
            return { job: id, adapter: !!byId[id].serve.adapter };
          }),
      )
      .slice(0, 4);
    var p = document.createElement("div");
    p.className = "pair n" + cols.length;
    p.innerHTML = cols
      .map(function (c, i) {
        var j = byId[c.job];
        var lab = j ? serverLabel(j) : "#" + c.job;
        if (j && j.serve.adapter && !c.adapter) lab = (j.serve.model || j.name) + " (base) · #" + j.id;
        return (
          '<div class="col' +
          (i === 0 ? " tuned" : "") +
          '"><small>' +
          esc(lab) +
          '</small><div class="txt"></div></div>'
        );
      })
      .join("");
    $("#chat-msgs").appendChild(p);
    var tx = p.querySelectorAll(".txt");
    done = Promise.all(
      cols.map(function (c, i) {
        return streamAnswer(history, c.adapter, tx[i], c.job);
      }),
    ).then(function (a) {
      return a[0];
    });
  } else if (chat.mode === "both") {
    var els = addPair();
    done = streamAnswer(history, true, els[0]).then(function (a) {
      return streamAnswer(history, false, els[1]).then(function () {
        return a;
      });
    });
  } else {
    var el = addBot();
    done = streamAnswer(history, chat.mode !== "base", el);
  }
  scrollChat();
  return done
    .then(function (answer) {
      if (answer) chat.messages = history.concat([{ role: "assistant", content: answer }]);
      else chat.messages = history.slice(0, -1);
    })
    .then(function () {
      chat.busy = false;
      chat.ctrls = [];
      $("#chat-send").hidden = false;
      $("#chat-stop").hidden = true;
      $("#chat-input").focus();
    });
}
$("#chat-form").addEventListener("submit", function (e) {
  e.preventDefault();
  var box = $("#chat-input"),
    text = box.value.trim();
  if ((!text && !chat.pending.length) || chat.busy || !chat.job) return;
  if (!text) text = "Describe this.";
  box.value = "";
  ask(text);
});
$("#chat-input").addEventListener("keydown", function (e) {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    $("#chat-form").requestSubmit();
  }
});
$("#chat-stop").addEventListener("click", stopAll);
$("#chat-withlist").addEventListener("change", function (e) {
  if (e.target.id === "chat-cmpsel") chat.cmpPick = e.target.value;
});
$("#chat-withlist").addEventListener("click", function (e) {
  if (e.target.id === "chat-cmpgo") startCompare();
});
$("#chat-withlist").addEventListener("change", function (e) {
  var b = e.target.closest("[data-with]");
  if (!b) return;
  var n = Object.keys(chat.with).filter(function (id) {
    return chat.with[id];
  }).length;
  if (b.checked && n >= 3) {
    b.checked = false;
    toast("Compare with at most three other servers.");
    return;
  }
  chat.with[b.getAttribute("data-with")] = b.checked;
});
$("#chat-clear").addEventListener("click", function () {
  stopAll();
  chat.messages = [];
  chat.pending = [];
  renderAttached();
  $("#chat-msgs").innerHTML = "";
});
$("#chat-attachbtn").addEventListener("click", function () {
  $("#chat-file").click();
});
$("#chat-file").addEventListener("change", function (e) {
  attachFiles(e.target.files);
  e.target.value = "";
});
$("#chat-files").addEventListener("click", function (e) {
  var b = e.target.closest("[data-rm]");
  if (b) {
    chat.pending.splice(parseInt(b.getAttribute("data-rm"), 10), 1);
    renderAttached();
  }
});
$("#chat-mode").addEventListener("click", function (e) {
  var b = e.target.closest("button");
  if (b && !b.disabled) setMode(b.getAttribute("data-m"));
});
$("#chat-withlist").addEventListener("click", function (e) {
  var b = e.target.closest("[data-ep]"),
    id = b && b.getAttribute("data-ep");
  if (!b || b.disabled || id === String(chat.job)) return;
  stopAll();
  chat.job = id;
  delete chat.with[id];
  chat.messages = [];
  $("#chat-msgs").innerHTML = "";
  renderChat();
});
$("#chat-temp").addEventListener("input", function () {
  $("#chat-tempv").textContent = Number(this.value).toFixed(1);
});
function evExtra(o) {
  var X = launchForm.evx || {};
  return (
    "<label>Questions per batch" +
    ti("How many questions go through the model at once. Auto finds the largest that fits in memory.") +
    ' <input id="f-evbs" type="number" min="1" max="1024" value="' +
    esc(X.bs || "") +
    '" placeholder="auto" style="width:110px"></label>'
  );
}
function evRes(o) {
  var X = launchForm.evx || {},
    gpn = parseInt(o.gpus_per_node, 10) || 1,
    g = [],
    i;
  for (i = 1; i <= gpn; i++)
    g.push(
      '<option value="' + i + '"' + (String(X.gp || "1") === String(i) ? " selected" : "") + ">" + i + "</option>",
    );
  var dt = ["bfloat16", "float16", "float32"]
    .map(function (d) {
      return "<option" + ((X.dt || "bfloat16") === d ? " selected" : "") + ">" + d + "</option>";
    })
    .join("");
  return (
    '<div class="srow"><label class="lbl">Resources</label><div class="chips evres">' +
    "<label>Nodes" +
    ti(
      "More than one node is for a model too big for one node: vLLM splits it over all the nodes and the same tests ask it. Needs vLLM; 4-bit is then not used.",
    ) +
    ' <input id="f-evnd" type="number" min="1" max="' +
    (o.max_nodes || 64) +
    '" value="' +
    esc(X.nd || "1") +
    '" style="width:80px"' +
    (o.vllm ? "" : ' disabled title="Needs vLLM"') +
    "></label>" +
    "<label>GPUs" +
    ti("Spread the model over several GPUs of the node, for a model too big for one GPU. The job is always one node.") +
    ' <select id="f-evgp" style="width:80px">' +
    g.join("") +
    "</select></label>" +
    "<label>Precision" +
    ti("Number format the model is loaded in. bfloat16 is what training used.") +
    ' <select id="f-evdt" style="width:130px">' +
    dt +
    "</select></label>" +
    "</div></div>"
  );
}
function evTd(o) {
  var X = launchForm.evx || {};
  return (
    '<div class="evres" style="margin-top:8px">' +
    "<label>Tests folder" +
    ti("A folder of your own test definitions. Empty uses the usual tasks folder of your run folder.") +
    ' <input id="f-evtd" data-path="data" type="text" value="' +
    esc(X.td || "") +
    '" placeholder="tasks folder of your run folder" style="width:340px"></label>' +
    "</div>"
  );
}
function startClick(e) {
  var s = e.target.closest("[data-start]");
  if (!s) return;
  launchForm.own.open = false;
  if (s.getAttribute("data-tool")) launchForm.tl.tool = s.getAttribute("data-tool");
  openStart(s.getAttribute("data-start"), s.getAttribute("data-run"));
}
["#runs", "#jobs", "#models", "#datasec", "#evrows", "#chat-info", "#pop", "#rpanel"].forEach(function (id) {
  $(id).addEventListener("click", startClick);
}); // the buttons of the Runs table, the empty Jobs box and the Models list
