/* More training data beside the first: each with its share of the training. r.mix = [{path, other, typed, weight}] */
function mixPath(m) {
  return m.other ? (m.typed || "").trim() : m.path;
}
function mixName(p) {
  var c = ((launchForm.opts || {}).caches || []).filter(function (x) {
    return x.path === p;
  })[0];
  return c && c.name
    ? c.name
    : String(p || "")
        .split("/")
        .filter(Boolean)
        .pop() || "…";
}
function mixAll(r) {
  return [{ path: r.trainOther ? r.trainPath : r.train, weight: r.trainWeight }].concat(
    (r.mix || []).map(function (m) {
      return { path: mixPath(m), weight: m.weight };
    }),
  );
}
function mixSay(r) {
  var all = mixAll(r),
    given = all.filter(function (m) {
      return String(m.weight || "").trim() !== "";
    });
  if (
    all.some(function (m) {
      return !m.path;
    })
  )
    return "Choose the added data.";
  if (!given.length)
    return "Every row is read once an epoch, so a larger dataset counts for more. Fill in the shares to decide it yourself.";
  if (given.length < all.length) return "Give every dataset a share, or leave them all empty.";
  if (
    all.some(function (m) {
      return !(parseFloat(m.weight) > 0);
    })
  )
    return "A share is a number above 0.";
  var sum = all.reduce(function (a, m) {
    return a + parseFloat(m.weight);
  }, 0);
  return (
    "The model learns from " +
    all
      .map(function (m) {
        return Math.round((1000 * parseFloat(m.weight)) / sum) / 10 + "% " + mixName(m.path);
      })
      .join(", ") +
    ". A small dataset is read again as often as its share needs."
  );
}
function mixRows(r, tr) {
  var more = r.mix || [],
    add = '<button class="btn small" type="button" data-mixadd="1">Add another dataset</button>';
  if (!more.length) return '<div class="srow">' + add + "</div>";
  var box = function (id, v, what) {
    return (
      '<input id="' +
      id +
      '" type="text" inputmode="decimal" value="' +
      esc(v || "") +
      '" placeholder="share" aria-label="Share of ' +
      esc(what) +
      '" style="width:84px;flex:none;height:32px;min-height:0;padding-top:0;padding-bottom:0">'
    );
  };
  return (
    '<div class="srow"><label class="lbl">Mixed training data</label>' +
    '<div style="display:flex;gap:8px;align-items:center;margin-bottom:8px"><div style="flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">' +
    esc(mixName(r.trainOther ? r.trainPath : r.train)) +
    "</div>" +
    box("f-mixw", r.trainWeight, "the first dataset") +
    '<span style="width:72px;flex:none"></span></div>' +
    more
      .map(function (m, i) {
        var oth = m.other || !tr.length;
        return (
          '<div style="display:flex;gap:8px;align-items:flex-start;margin-bottom:8px"><div style="flex:1;min-width:0">' +
          (tr.length
            ? '<select id="f-mix' +
              i +
              '" data-mixsel="' +
              i +
              '" aria-label="Added dataset ' +
              (i + 1) +
              '">' +
              cacheOptions(tr, m.path, false, oth, r.model) +
              "</select>"
            : "") +
          (oth
            ? '<input id="f-mixp' +
              i +
              '" data-mixtyped="' +
              i +
              '" data-path="dir" type="text" value="' +
              esc(m.typed || "") +
              '" placeholder="/path/to/the/tokenized/training/folder"' +
              (tr.length ? ' style="margin-top:8px"' : "") +
              ">"
            : "") +
          "</div>" +
          box("f-mixw" + i, m.weight, "added dataset " + (i + 1)) +
          '<button class="btn small" type="button" data-mixdel="' +
          i +
          '" style="width:72px;flex:none">Remove</button></div>'
        );
      })
      .join("") +
    '<div class="sub keep" id="f-mixsay">' +
    esc(mixSay(r)) +
    '</div><div class="sub">Train on several datasets in one run. All of them must be tokenized for this model with the same sequence length. The shares are relative: 70 and 30 mean the same as 7 and 3.</div>' +
    add +
    "</div>"
  );
}
function modelOptions(cat, sel, other) {
  var none = !sel && !other ? '<option value="" selected disabled>Choose a model …</option>' : "";
  var item = function (m) {
    return (
      '<option value="' +
      esc(m.path) +
      '"' +
      (!other && m.path === sel ? " selected" : "") +
      ">" +
      esc(
        m.name +
          " · " +
          (m.kind === "multimodal" ? "multimodal" : "text") +
          (m.size_gb ? " · " + m.size_gb + " GB" : "") +
          (m.custom_code ? " · own code" : ""),
      ) +
      "</option>"
    );
  };
  var sh = cat.filter(function (m) {
      return m.group === "shared";
    }),
    mine = cat.filter(function (m) {
      return m.group !== "shared";
    });
  return (
    none +
    (sh.length ? '<optgroup label="Shared on this cluster">' + sh.map(item).join("") + "</optgroup>" : "") +
    (mine.length ? '<optgroup label="Yours">' + mine.map(item).join("") + "</optgroup>" : "") +
    '<option value="__other"' +
    (other ? " selected" : "") +
    ">Another folder (type its path) …</option>"
  );
}
function aliasNames() {
  var out = [];
  (launchForm.opts.models || []).forEach(function (m) {
    (m.aliases || []).forEach(function (a) {
      if (out.indexOf(a) < 0) out.push(a);
    });
  });
  return out;
}
function methodOk(o, m, kind) {
  var x = (o.methods || {})[m];
  return !!x && (x.kinds || ["text", "multimodal"]).indexOf(kind) >= 0;
}
function det(r, key, title, body) {
  return (
    '<div class="srow"><details data-od="' +
    key +
    '"' +
    (r.open[key] ? " open" : "") +
    "><summary>" +
    title +
    "</summary>" +
    body +
    "</details></div>"
  );
}
function settingRow(f, v) {
  var h = f.help ? esc(f.help) : "",
    d =
      f.default === null || f.default === undefined
        ? ""
        : typeof f.default === "object"
          ? JSON.stringify(f.default)
          : String(f.default),
    id = "s-" + f.key,
    ctl;
  if (f.type === "bool")
    ctl =
      '<select data-set="' +
      esc(f.key) +
      '"><option value="">default (' +
      esc(d) +
      ')</option><option value="true"' +
      (v === "true" ? " selected" : "") +
      '>true</option><option value="false"' +
      (v === "false" ? " selected" : "") +
      ">false</option></select>";
  else
    ctl =
      '<input type="text" data-set="' +
      esc(f.key) +
      '" value="' +
      esc(v || "") +
      '" placeholder="' +
      (d === "" ? (f.optional ? "not set" : "empty") : "default " + esc(d)) +
      '">';
  return (
    '<div class="setrow" data-find="' +
    esc((f.key + " " + (f.help || "")).toLowerCase()) +
    '"><div class="setkey"><code>' +
    esc(f.name) +
    '</code><span class="muted"> ' +
    esc(f.type === "text-or-list" ? "text or list" : f.type) +
    "</span></div>" +
    ctl +
    (h ? '<div class="sub">' + h + "</div>" : "") +
    "</div>"
  );
}
function allSettings(o, r) {
  if (!r.open.all)
    return '<div class="sub">Every option of a recipe, with what it does. Leave a box empty to keep the value above.</div>';
  var n = Object.keys(r.settings).length;
  return (
    '<div class="sub">Every option of a recipe. Leave a box empty to keep the value the recipe above sets; what you type here wins. <span id="f-setcount">' +
    (n ? n + " changed" : "") +
    "</span></div>" +
    '<input id="f-rfind" type="search" placeholder="Search the options, for example learning, offload, video" style="margin:8px 0">' +
    '<div id="f-setlist">' +
    (o.schema || [])
      .map(function (g) {
        return (
          '<div class="setgroup" data-section="' +
          esc(g.section) +
          '"><div class="settitle">' +
          esc(g.section) +
          "</div>" +
          g.fields
            .map(function (f) {
              return settingRow(f, r.settings[f.key]);
            })
            .join("") +
          "</div>"
        );
      })
      .join("") +
    "</div>"
  );
}
function customForm(o, r) {
  var st = o.starters || [],
    rs = (o.recipes || []).filter(function (x) {
      return !x.tokenize;
    });
  var opts =
    '<option value="">Start from …</option>' +
    (st.length
      ? '<optgroup label="Starters shipped with ExaAI">' +
        st
          .filter(function (x) {
            return !x.tokenize;
          })
          .map(function (x) {
            return (
              '<option value="starter:' +
              esc(x.file) +
              '"' +
              (r.base === "starter:" + x.file ? " selected" : "") +
              ">" +
              esc(x.label) +
              "</option>"
            );
          })
          .join("") +
        "</optgroup>"
      : "") +
    (rs.length
      ? '<optgroup label="Your recipes">' +
        rs
          .map(function (x) {
            return (
              '<option value="recipe:' +
              esc(x.file) +
              '"' +
              (r.base === "recipe:" + x.file ? " selected" : "") +
              ">" +
              esc(recipeName(x.file)) +
              "</option>"
            );
          })
          .join("") +
        "</optgroup>"
      : "");
  return (
    '<div class="srow"><label class="lbl" for="f-rbase">The recipe</label><div class="chips"><select id="f-rbase">' +
    opts +
    '</select><button class="btn small" id="f-rload" type="button">Load it here</button></div>' +
    '<textarea id="f-ryaml" rows="16" spellcheck="false" style="width:100%;margin-top:8px;font-family:var(--mono,monospace);font-size:13px" placeholder="model:\n  name: /path/to/model\ndata:\n  tokenized_path: /path/to/cache\ntraining:\n  max_steps: 300 …">' +
    esc(r.yaml) +
    "</textarea>" +
    '<div class="sub">The whole recipe as YAML. A starter or recipe loaded here is saved under your name above, with its own run name and checkpoint folder. Fill every <code>&lt;project&gt;</code> placeholder before saving.</div></div>'
  );
}
function recipeForm(o) {
  var r = launchForm.rc,
    caches = o.caches || [],
    tr = caches.filter(function (c) {
      return c.side !== "val";
    }),
    va = caches.filter(function (c) {
      return c.side !== "train";
    });
  if (
    !r.trainOther &&
    r.train &&
    !caches.some(function (c) {
      return c.path === r.train;
    })
  )
    r.train = ""; /* nothing is chosen for the user */
  if (
    !r.valOther &&
    r.val &&
    !caches.some(function (c) {
      return c.path === r.val;
    })
  )
    r.val = "";
  var cat = o.model_catalog || [],
    prep0 = !!r.prepOnly;
  var cm0 = cat.filter(function (m) {
    return m.path === r.model;
  })[0];
  if (cm0 && !prep0) r.kind = cm0.kind;
  var mode = r.dataMode || (caches.length ? "ready" : "raw");
  if (!r.valOther && launchForm.rcValTouched !== true)
    r.val = r.train
      ? pairedVal(r, va, caches)
      : ""; /* validation follows the training data the user picked */ /* validation follows the training data, unless the user chose it */
  var methods = Object.keys(o.methods || {}).filter(function (m) {
    return !r.kind ? methodOk(o, m, "text") || methodOk(o, m, "multimodal") : methodOk(o, m, r.kind);
  });
  if (r.method && methods.indexOf(r.method) < 0) r.method = "";
  var multi = r.kind === "multimodal",
    custom = !r.prepOnly && r.method === "custom",
    prep = !!r.prepOnly;
  if (prep) mode = "raw";
  else mode = "ready";
  var h =
    (prep
      ? '<div class="srow"><label class="lbl req" for="f-rpname">Name</label><input id="f-rpname" type="text" value="' +
        esc(r.pname || "") +
        '" maxlength="61" placeholder="my-data"><div class="sub keep nametaken" id="f-rpwarn"' +
        (pnameTaken(r.pname) ? "" : " hidden") +
        ">" +
        esc(pnameWarn(r.pname)) +
        '</div></div><div class="sec">The model</div>'
      : '<div class="srow intro"><b>What is a recipe?</b> It is the saved list of choices for one training run: which model to teach, which examples to teach it with, and for how long. You make it once here, then <b>Train</b> runs it on the cluster. Unsure about a choice? Leave it as it is: the defaults suit a first run.</div>' +
        (gpuRow(o) ? '<div class="sec">The GPU</div>' + gpuRow(o) : "") +
        '<div class="sec">The model</div><div class="srow half"><label class="lbl req" for="f-rname">Name of the recipe</label><input id="f-rname" type="text" value="' +
        esc(r.name) +
        '" maxlength="61" placeholder="my-run"><div class="sub">A short name for this run. It is the file name: <code>recipes/' +
        esc(r.name || "name") +
        ".yaml</code>.</div></div>") +
    (prep
      ? '<div class="srow"><label class="lbl req">Kind of model</label><div class="chips">' +
        chip("Language model", r.kind === "text", 'data-kind="text"') +
        chip("Multimodal model (images, video, audio)", multi, 'data-kind="multimodal"') +
        '</div><div class="sub">A language model reads and writes text. A multimodal model also looks at images, video or audio.</div></div>'
      : "") /* training: language and vision-language models have forms of their own */ +
    (multi
      ? '<div class="srow"><label class="lbl req">The data holds</label><div class="chips">' +
        ["image", "video", "audio"]
          .map(function (m) {
            return chip(m, r.mods.indexOf(m) >= 0, 'data-mod="' + m + '"');
          })
          .join("") +
        '<span class="muted">besides text</span></div></div>'
      : "") +
    (prep
      ? ""
      : '<div class="srow"><label class="lbl req">Method</label><div class="chips">' +
        methods
          .map(function (m) {
            return chip(
              o.methods[m].label + (m === (multi ? "fsdp" : "qlora") ? " · start here" : ""),
              r.method === m,
              'data-method="' + m + '"',
            );
          })
          .join("") +
        '</div><div class="sub">' +
        esc((o.methods[r.method] || {}).about || "") +
        '</div><div class="sub">The method decides how the model is spread over the GPUs. If you are new, keep the one marked start here.</div></div>' +
        (r.method === "custom"
          ? ""
          : '<div class="srow"><label class="lbl">What to train</label><div class="chips">' +
            chip("A small add-on (LoRA)", r.tuning !== "full", 'data-tuning="lora"') +
            chip("The whole model (full fine-tune)", r.tuning === "full", 'data-tuning="full"') +
            "</div>" +
            '<div class="sub">' +
            (r.tuning === "full"
              ? "Trains every weight of the model. It can learn more, but it needs far more GPU memory (every weight, its gradient and the optimizer state) and disk for the checkpoints, so use FSDP2 or HSDP on several nodes. The result stays in the checkpoints: Chat, Benchmark and Register on this page need an adapter, so they are not offered for a full fine-tune yet. Needs a smaller learning rate, which is set for you."
              : "LoRA keeps the model as it is and trains a small add-on on top: far less memory and disk, and the usual choice. QLoRA does the same on a model squeezed to 4 bits.") +
            "</div></div>") +
        /* named right after choosing what is trained: an adapter or a whole model */
        '<div class="srow"><label class="lbl" for="f-rsave">' +
        (r.tuning === "full" ? "Name of the trained model" : "Name of the adapter") +
        '</label><input id="f-rsave" type="text" value="' +
        esc(r.save) +
        '" maxlength="61" placeholder="' +
        esc(r.name || "same as the recipe") +
        '" spellcheck="false" autocomplete="off">' +
        '<div class="sub">Used for the checkpoint folder and the MLflow run. Empty: the recipe name.</div></div>');
  if (custom) {
    h += '<div class="sec">The recipe</div>' + customForm(o, r);
  } else {
    var typed =
      r.modelOther ||
      !cat.length ||
      (r.model &&
        !cat.some(function (m) {
          return m.path === r.model;
        }));
    h +=
      '<div class="srow"><label class="lbl req" for="f-rmodelsel">' +
      (prep ? "Model whose tokenizer to use" : "Base model") +
      "</label>" +
      (cat.length ? '<select id="f-rmodelsel">' + modelOptions(cat, r.model, typed) + "</select>" : "") +
      (typed
        ? '<input id="f-rmodel" data-path="dir" type="text" value="' +
          esc(r.model) +
          '" placeholder="/path/to/' +
          (multi ? "Qwen3-VL-8B-Instruct" : "Qwen3-14B") +
          '"' +
          (cat.length ? ' style="margin-top:8px"' : "") +
          ">"
        : "") +
      '<div class="sub">The model you want to teach. Pick one shared on this cluster, or type the path of your own Hugging Face model folder. It has to be on disk already: the machines that run training have no internet.</div>' +
      (prep
        ? ""
        : '<div style="margin-top:8px"><button class="btn small" type="button" data-reco="1"' +
          (r.reco && r.reco.busy ? " disabled" : "") +
          ">" +
          (r.reco && r.reco.busy ? "Working it out …" : "Suggest a setup for this model") +
          "</button></div>") +
      (r.reco && r.reco.err ? '<div class="sub" style="color:var(--bad)">' + esc(r.reco.err) + "</div>" : "") +
      (r.reco && r.reco.data
        ? '<div class="startnote" style="margin-top:8px"><b>Suggested and filled in below:</b> ' +
          esc(r.reco.say) +
          ' <span class="muted">' +
          esc((r.reco.data.reasons && r.reco.data.reasons[0]) || "") +
          "</span>" +
          (r.reco.data.nodes
            ? '<div class="muted" style="margin-top:4px">Use about ' +
              esc(r.reco.data.nodes) +
              (r.reco.data.nodes === 1 ? " node" : " nodes") +
              " when you train it.</div>"
            : "") +
          "</div>"
        : "") +
      (cat.filter(function (m) {
        return m.path === r.model && m.custom_code;
      })[0]
        ? '<div class="sub"><b>This model comes with its own code</b> (the Param models do), so the recipe turns on <code>trust_remote_code</code>. Only use model folders you trust.</div>'
        : "") +
      "</div>";
    h += '<div class="sec">' + (prep ? "Your files" : "The data") + "</div>";
    if (mode === "ready") {
      var trOther = r.trainOther || !tr.length,
        vaOther = r.valOther;
      var trSel = caches.filter(function (c) {
        return c.path === r.train;
      })[0];
      h +=
        '<div class="srow half"><label class="lbl req" for="f-rtrain">Training data</label>' +
        (tr.length ? '<select id="f-rtrain">' + cacheOptions(tr, r.train, false, trOther, r.model) + "</select>" : "") +
        (trOther
          ? '<input id="f-rtrain-path" data-path="dir" type="text" value="' +
            esc(r.trainPath) +
            '" placeholder="/path/to/the/tokenized/training/folder"' +
            (tr.length ? ' style="margin-top:8px"' : "") +
            ">"
          : "") +
        (trSel && !sameFamily(trSel.model, r.model)
          ? '<div class="sub keep" style="color:var(--warn)">Made for ' +
            esc(trSel.model) +
            ". It does not fit this model if the tokenizers differ.</div>"
          : "") +
        '<div class="sub">The examples the model learns from, already turned into numbers.' +
        (tr.length ? "" : " None was found in the usual places: type the folder, or prepare your files first.") +
        "</div></div>" +
        mixRows(r, tr) +
        '<div class="srow half"><label class="lbl" for="f-rval">Validation data</label><select id="f-rval">' +
        cacheOptions(va, r.val, true, vaOther, r.model) +
        "</select>" +
        (vaOther
          ? '<input id="f-rval-path" data-path="dir" type="text" value="' +
            esc(r.valPath) +
            '" placeholder="/path/to/the/tokenized/validation/folder" style="margin-top:8px">'
          : "") +
        '<div class="sub">Examples kept aside to check progress. The model never learns from them, so a better score here means it is really improving. Optional.</div></div>' +
        '<div class="srow"><button class="btn small" type="button" data-prepnew="1">Prepare new data</button></div>';
    } else {
      var fl = multi
        ? ["chatml", "llava", "caption", "vqa", "transcription", "openai"]
        : [
            "chatml",
            "alpaca",
            "sharegpt",
            "prompt_completion",
            "dolly",
            "qa",
            "scored_response",
            "tool_calling",
            "reasoning",
          ];
      if (r.raw.format && fl.indexOf(r.raw.format) < 0) r.raw.format = "";
      var pickedPics = ((pathOpts && pathOpts.datasets) || []).some(function (d) {
        var v = d.versions[0];
        return v && v.layout === "image_folder" && d.name + " v" + v.version === r.raw.pick;
      });
      var savedRaw = ((pathOpts && pathOpts.datasets) || [])
        .map(function (d) {
          return { name: d.name, v: d.versions[0] };
        })
        .filter(function (x) {
          return x.v && x.v.kind !== "tokenized";
        });
      var rkey = function (x) {
        return x.name + " v" + x.v.version;
      };
      var rtrain = function (x) {
        return (x.v.parts && x.v.parts.train) || x.v.path;
      };
      var rawCustom = !savedRaw.some(function (x) {
        return rtrain(x) === r.raw.train && rkey(x) === r.raw.pick;
      });
      if (savedRaw.length)
        h +=
          '<div class="srow"><label class="lbl">Saved data</label><div class="chips">' +
          savedRaw
            .map(function (x) {
              return chip(
                rkey(x),
                !rawCustom && rkey(x) === r.raw.pick,
                'data-rawpick="' +
                  esc(rtrain(x)) +
                  '" data-rawval="' +
                  esc((x.v.parts && x.v.parts.val) || "") +
                  '" data-rawkey="' +
                  esc(rkey(x)) +
                  '" data-rawlay="' +
                  esc(x.v.layout || "") +
                  '" title="' +
                  esc(x.v.path) +
                  (x.v.parts ? " · " + partsText(x.v.parts) : "") +
                  '"',
              );
            })
            .join("") +
          chip("Custom path", rawCustom && (r.raw.pick === "custom" || !!r.raw.train), 'data-rawpick=""') +
          "</div></div>";
      h +=
        '<div class="srow"><label class="lbl" for="f-rawtrain">Files</label>' +
        '<div class="flab req">Training</div><input id="f-rawtrain" data-path="data" type="text" value="' +
        esc(r.raw.train) +
        '" placeholder="/path/to/train.jsonl">' +
        '<div class="flab">Validation <span class="muted">(optional)</span></div><input id="f-rawval" data-path="data" type="text" value="' +
        esc(r.raw.val) +
        '" placeholder="/path/to/validation.jsonl">' +
        (multi
          ? '<div class="flab">Media folder <span class="muted">(optional)</span></div><input id="f-rawmedia" data-path="dir" type="text" value="' +
            esc(r.raw.media) +
            '" placeholder="the folder the image, video or audio paths are relative to">'
          : "") +
        '<div class="sub">JSONL, JSON, CSV, TSV, Parquet or Arrow; one example per row' +
        (multi ? ", with the paths of its images, video or audio" : "") +
        ".</div></div>" +
        (pickedPics
          ? '<div class="srow"><label class="lbl req">Format</label><div class="note-card">Pictures in class folders. Each picture becomes one example: the picture, the question &ldquo;What is in this picture?&rdquo;, and its class name as the answer.</div></div>'
          : '<div class="srow"><label class="lbl req">Format</label><div class="chips">' +
            fl
              .map(function (f) {
                return chip(f, r.raw.format === f, 'data-fmt="' + f + '"');
              })
              .join("") +
            "</div>" +
            (multi
              ? '<div class="sub">' +
                ({
                  chatml: "messages whose content is a list of parts (image, video, audio, text)",
                  llava: "a media column and conversations from human / gpt, with &lt;image&gt; markers",
                  caption: "a media column and a caption",
                  vqa: "a media column, a question and an answer",
                  transcription: "an audio column and its transcript",
                  openai: "OpenAI-style messages with image_url, video_url or audio_url parts",
                }[r.raw.format] || "") +
                ".</div>"
              : '<div class="sub">How the columns of your file are laid out. chatml: a list of messages with roles.</div>') +
            "</div>") +
        '<div class="srow half"><label class="lbl" for="f-rawseq">Sequence length</label><input id="f-rawseq" type="number" min="128" value="' +
        esc(r.raw.seq) +
        '" placeholder="' +
        (multi ? "1280" : "4096") +
        '"><div class="sub">The longest example kept, in tokens. Recipes that use this data train at the same length.</div></div>';
    }
    if (prep) return h;
    h +=
      '<div class="sec">The training</div><div class="srow"><label class="lbl">How long</label><div class="chips">' +
      ["100", "300", "1000", "3000"]
        .map(function (s) {
          return chip(s + " steps", r.steps === s, 'data-steps="' + s + '"');
        })
        .join("") +
      '<span class="muted" style="margin:0 4px 0 8px">or</span><input id="f-rsteps" type="number" min="1" value="' +
      (["100", "300", "1000", "3000"].indexOf(r.steps) < 0 ? esc(r.steps) : "") +
      '" placeholder="steps"></div><div class="sub">One step teaches the model one batch of examples. 100 to 300 steps is a quick trial; use 1000 or more for a real run.</div></div>' +
      '<div class="srow half"><label class="lbl">Learning rate</label><div class="chips">' +
      (r.tuning === "full"
        ? [
            ["5e-6", "5e-6"],
            ["1e-5", "1e-5 (usual)"],
            ["2e-5", "2e-5"],
          ]
        : [
            ["5e-5", "5e-5"],
            ["1e-4", "1e-4 (usual)"],
            ["2e-4", "2e-4"],
          ]
      )
        .map(function (x) {
          return chip(x[1], r.lr === x[0], 'data-lr="' + x[0] + '"');
        })
        .join("") +
      '<span class="muted" style="margin:0 4px 0 8px">or</span><input id="f-rlr" type="text" inputmode="decimal" value="' +
      ((r.tuning === "full" ? ["5e-6", "1e-5", "2e-5"] : ["5e-5", "1e-4", "2e-4"]).indexOf(r.lr) < 0 ? esc(r.lr) : "") +
      '" placeholder="e.g. 3e-5" style="width:100px" spellcheck="false" autocomplete="off"></div><div class="sub">How big each learning step is. The usual value suits most runs; try a lower one if the loss jumps around.</div></div>' +
      (r.tuning === "full"
        ? ""
        : '<div class="srow half"><label class="lbl">LoRA rank</label><div class="chips">' +
          ["8", "16", "32"]
            .map(function (x) {
              return chip(x, r.rank === x, 'data-rank="' + x + '"');
            })
            .join("") +
          '<span class="muted" style="margin:0 4px 0 8px">or</span><input id="f-rrank" type="number" min="1" max="512" value="' +
          (["8", "16", "32"].indexOf(r.rank) < 0 ? esc(r.rank) : "") +
          '" placeholder="e.g. 64" style="width:96px"></div><div class="sub">Instead of changing the whole model, LoRA trains a small add-on. A larger rank can learn more and uses a little more memory.</div></div>') +
      '<div class="srow"><label class="lbl">Checkpoints</label><div class="chips">' +
      chip("Save them", r.ckpt !== "off" || r.tuning === "full", 'data-ckpt="on"') +
      (r.tuning === "full" ? "" : chip("Do not save", r.ckpt === "off", 'data-ckpt="off"')) +
      (r.ckpt === "off" && r.tuning !== "full"
        ? ""
        : '<span class="muted" style="margin:0 4px 0 8px"></span><label class="muted">every <input id="f-revery" type="number" min="1" value="' +
          esc(r.every) +
          '" placeholder="auto" style="width:90px"> steps</label>' +
          '<label class="muted">keep the newest <input id="f-rkeep" type="number" min="0" value="' +
          esc(r.keep) +
          '" placeholder="3" style="width:70px"></label>') +
      "</div>" +
      (r.ckpt === "off" && r.tuning !== "full"
        ? ""
        : '<div class="chips" style="margin-top:8px"><label class="muted" style="flex:1">Save them in <input id="f-rckdir" data-path="dir" type="text" value="' +
          esc(r.ckdir) +
          '" placeholder="default: checkpoints/ in your run folder" spellcheck="false" autocomplete="off" style="width:100%"></label></div>') +
      '<div class="sub">' +
      (r.ckpt === "off" && r.tuning !== "full"
        ? "Nothing is saved while training, so a run that stops cannot be continued with Resume; it has to start again. Only the final adapter is kept."
        : "A checkpoint is the saved state of the run, so one that stops can continue from it with Resume. Older ones are deleted so that only the newest few stay. " +
          (r.tuning === "full"
            ? "Each one holds every weight and the optimizer state, about five times the size of the model (an estimate: around 140 GB for a 14B model), so keep few and use a large disk."
            : "Each one holds only the trained add-on and its optimizer state (about 1 GB for a 14B model).") +
          " (0 keeps all.) Home folders fill up fast on a cluster: give a folder on a large disk (for example under /scratch) in Save them in. The recipe gets its own folder inside it, and Check first tells you whether there is room.") +
      "</div></div>" +
      parallelismExtras(r) +
      det(
        r,
        "more",
        "More options",
        '<div class="chips" style="margin-top:8px">' +
          '<label class="muted">Batch size <input id="f-rbatch" type="number" min="1" value="' +
          esc(r.batch) +
          '" placeholder="auto"></label>' +
          '<label class="muted">Gradient accumulation <input id="f-raccum" type="number" min="1" value="' +
          esc(r.accum) +
          '" placeholder="1"></label>' +
          '<label class="muted">Evaluate every <input id="f-revals" type="number" min="0" value="' +
          esc(r.evals) +
          '" placeholder="auto"> steps</label>' +
          (r.method === "hsdp"
            ? '<label class="muted">GPUs per shard group <input id="f-rhsdp" type="number" min="0" value="' +
              esc(r.hsdp) +
              '" placeholder="one node"></label>'
            : "") +
          (r.method === "pipeline"
            ? '<label class="muted">Stages <input id="f-rstages" type="number" min="2" value="' +
              esc(r.stages) +
              '" placeholder="4"></label><label class="muted">Micro-batches <input id="f-rmicro" type="number" min="1" value="' +
              esc(r.micro) +
              '" placeholder="2 x stages"></label>'
            : "") +
          "</div>" +
          '<div class="sub">Batch size: examples each GPU handles per step. Gradient accumulation: gather several batches before each update.  Evaluate every: how often to check against the validation data.</div>' +
          (r.method === "hsdp" || r.method === "pipeline"
            ? '<div class="sub">' +
              (r.method === "hsdp"
                ? "The shard group must divide the number of GPUs you start with."
                : "The number of GPUs must divide by the stages.") +
              " The check on the Train page tells you if it does not.</div>"
            : ""),
      );
  }
  h +=
    '<div class="sec">' +
    (custom ? "Settings on top" : "More") +
    "</div>" +
    det(
      r,
      "all",
      "All settings (" +
        (o.schema || []).reduce(function (n, g) {
          return n + g.fields.length;
        }, 0) +
        " options)",
      allSettings(o, r),
    );
  return h;
}

// Expert parallelism: DDP with a LoRA add-on only (the experts stay frozen and 16-bit).
function offersExpertParallel(r) {
  return r.method === "ddp" && r.tuning !== "full";
}

// Context parallelism: every method but Pipeline, for text models.
function offersContextParallel(r) {
  return ["ddp", "qlora", "fsdp", "hsdp"].indexOf(r.method) >= 0 && r.kind !== "multimodal";
}

// The "Parallelism extras" row of Create recipe: the fields the chosen method can use, or nothing.
function parallelismExtras(r) {
  const ep = offersExpertParallel(r);
  const cp = offersContextParallel(r);
  if (!ep && !cp) return "";
  let fields = "";
  let help = "";
  if (ep) {
    fields +=
      '<label class="muted">Expert parallelism: share the experts over <input id="f-rep" type="number" min="1" value="' +
      esc(r.ep) +
      '" placeholder="1" style="width:70px"> GPUs</label>';
    help +=
      "<b>Expert parallelism</b> is for mixture-of-experts models (Qwen3-30B-A3B, for example): each GPU of a group holds part of the experts. Measured on Qwen3-30B-A3B on two A100s: 34.6 GB per GPU instead of 61.6 GB, steps about twice as fast, the same loss. ";
  }
  if (cp) {
    fields +=
      '<label class="muted">Context parallelism <span class="chip">experimental</span>: cut each sequence over <input id="f-rcp" type="number" min="1" value="' +
      esc(r.cp) +
      '" placeholder="1" style="width:70px"> GPUs</label>';
    help +=
      "<b>Context parallelism</b> is for very long sequences of text models (dense or mixture-of-experts) that do not fit otherwise: it saves memory (Qwen3-14B at 8,192 tokens: 41 GB per GPU instead of 55 GB) but is slower. ";
  }
  help +=
    (ep && cp ? "The two can be used together. " : "") +
    "The number must divide the GPUs of the job. Leave 1 for none.";
  return (
    '<div class="srow"><label class="lbl">Parallelism extras</label><div class="chips">' +
    fields +
    '</div><div class="sub">' +
    help +
    "</div></div>"
  );
}
