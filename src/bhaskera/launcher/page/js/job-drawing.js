/* "How it runs": a job drawn from its own settings (api/flow). Training, data preparation, a benchmark or a chat server. */
var FL = { job: null, data: {}, back: null };
function flN(n) {
  n = Number(n);
  return isFinite(n) ? n.toLocaleString("en-US") : String(n);
}
function flLr(x) {
  x = Number(x);
  if (!isFinite(x)) return String(x);
  if (x === 0) return "0";
  var e = Math.floor(Math.log10(Math.abs(x))),
    m = x / Math.pow(10, e);
  return Math.round(m * 10) / 10 + "e" + e;
}
function flT(x, y, s, c, a) {
  return (
    '<text x="' +
    x +
    '" y="' +
    y +
    '"' +
    (c ? ' class="' + c + '"' : "") +
    (a ? ' text-anchor="' + a + '"' : "") +
    ">" +
    esc(String(s)) +
    "</text>"
  );
}
function flR(x, y, w, h, c, ex) {
  return '<rect x="' + x + '" y="' + y + '" width="' + w + '" height="' + h + '" class="' + c + '"' + (ex || "") + "/>";
}
function flA(d, blue) {
  return (
    '<path d="' + d + '" class="' + (blue ? "fa2" : "fa") + '" marker-end="url(#' + (blue ? "flab" : "fla") + ')"/>'
  );
}
function flCut(s, n) {
  s = String(s || "");
  return s.length > n ? s.slice(0, n - 1) + "…" : s;
}
var FL_DEFS =
  '<defs><marker id="fla" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" class="fmk"/></marker>' +
  '<marker id="flab" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="11" markerHeight="11" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" class="fmk2"/></marker>' +
  '<marker id="flring" viewBox="0 0 10 10" refX="5" refY="5" markerUnits="userSpaceOnUse" markerWidth="22" markerHeight="22" orient="auto"><path d="M0 0L10 5L0 10z" class="fmk2"/></marker><pattern id="flhat" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="5" height="5" class="fhb"/><line x1="0" y1="0" x2="0" y2="5" class="fhl"/></pattern></defs>';
function flSvg(h, body, label) {
  return (
    '<svg class="fl" viewBox="0 0 1400 ' +
    h +
    '" role="img" aria-label="' +
    esc(label) +
    '">' +
    FL_DEFS +
    body +
    "</svg>"
  );
}
function flModelName(m) {
  return (m && m.name) || "the model";
}
function flIsMoe(m) {
  return !!(m && m.experts > 1);
}

/* ---------- training ---------- */
function flTrain(d, r) {
  var m = d.model || {},
    me = d.method || {},
    da = d.data || {},
    t = d.train || {},
    di = d.dist || {},
    ck = d.ckpt || {},
    moe = flIsMoe(m);
  var N = Math.max(1, r.nodes || 1),
    G = Math.max(1, GPN || 1),
    W = N * G,
    lora = me.lora,
    s = "";
  s += flT(30, 22, "How a step runs", "k");
  /* data */
  s +=
    '<g transform="translate(30,90)"><ellipse cx="45" cy="70" rx="40" ry="10" class="ftl"/>' +
    flR(5, 40, 80, 30, "ftl0") +
    '<line x1="5" y1="40" x2="5" y2="70" class="ftll"/><line x1="85" y1="40" x2="85" y2="70" class="ftll"/><ellipse cx="45" cy="40" rx="40" ry="10" class="ftl"/><ellipse cx="45" cy="16" rx="40" ry="10" class="ftl2"/>' +
    flT(45, 100, flCut(da.name || "training data", 18), "t", "middle") +
    flT(45, 116, "tokenized · " + flN(da.seq_len) + (da.packing ? ", packed" : ""), "s", "middle");
  if (da.val)
    s += flR(0, 126, 72, 8, "fteal") + flR(74, 126, 16, 8, "fgrn") + flT(45, 148, "train · validation", "m", "middle");
  else s += flR(0, 126, 90, 8, "fteal") + flT(0, 148, "train only", "m");
  if (
    (da.modalities || []).some(function (x) {
      return x !== "text";
    })
  )
    s += flT(
      45,
      166,
      "with " +
        da.modalities
          .filter(function (x) {
            return x !== "text";
          })
          .join(", "),
      "s",
      "middle",
    );
  s += "</g>" + flA("M125 145 H170");
  s +=
    '<g transform="translate(176,116)">' +
    flR(0, 0, 84, 58, "fbx") +
    flT(42, 20, "Ray Data", "t", "middle") +
    flT(42, 36, flN(t.batch) + " row" + (t.batch == 1 ? "" : "s") + " per GPU", "s", "middle") +
    (t.grad_accum > 1 ? flT(42, 50, "× " + t.grad_accum + " before a step", "s", "middle") : "") +
    "</g>";
  /* the GPUs: what each one holds */
  var st = di.strategy || "fsdp",
    frac = 1,
    idx = function () {
      return 0;
    },
    cap;
  if (me.qlora || st === "ddp") {
    cap =
      "A full copy of the model on each of the " +
      W +
      " GPU" +
      (W > 1 ? "s" : "") +
      " (DDP)" +
      (me.qlora ? ", in 4 bits (QLoRA)" : "");
  } else if (st === "hsdp") {
    var S = di.hsdp_shard || G;
    frac = 1 / S;
    idx = function (g) {
      return g % S;
    };
    cap = "Weights split in " + S + " inside each group, copied across groups (HSDP)";
  } else if (st === "pipeline") {
    var P = di.stages || 4;
    frac = 1 / P;
    idx = function (g) {
      return g % P;
    };
    cap = "Layers split over " + P + " GPUs (pipeline, " + di.microbatches + " micro-batches)";
  } else {
    frac = 1 / W;
    idx = function (g) {
      return g;
    };
    cap = "Weights split in " + W + " (FSDP)";
  }
  var efrac = frac,
    eidx = idx;
  if (moe && di.ep > 1) {
    efrac = 1 / di.ep;
    eidx = function (g) {
      return g % di.ep;
    };
    cap += " · experts split in " + di.ep + " (expert parallel)";
  }
  if (di.cp > 1) cap += " · each sequence split over " + di.cp + " GPUs (context parallel)";
  if (di.cpu_offload) cap += " · weights kept in CPU memory";
  var nodes = N > 1 ? [0, N - 1] : [0],
    gpus = G > 1 ? [0, G - 1] : [0],
    gh = 52,
    nh = 16 + gpus.length * gh,
    y0 = 34 + (N > 1 ? 0 : ((124 - nh) / 2) | 0);
  var bar = function (x, y, f, k, cl, bg) {
    var w = 96,
      pw = Math.max(3, w * f),
      px = x + Math.min(w - pw, w * f * k);
    return flR(x, y, w, 24, bg) + flR(px.toFixed(1), y, pw.toFixed(1), 24, cl);
  };
  s += flT(490, 22, flCut(cap, 92), "s", "middle");
  nodes.forEach(function (n, ni) {
    var ny = y0 + ni * (nh + 10);
    s +=
      flR(322, ny, 336, nh, "fgr") +
      flT(
        330,
        ny + 13,
        "node " + (n + 1) + (N > 2 && ni === 1 ? "  ·  " + (N - 2) + " more like it in between" : ""),
        "m",
      );
    gpus.forEach(function (gi, gj) {
      var g = n * G + gi,
        gy = ny + 16 + gj * gh;
      s += '<g transform="translate(334,' + gy + ')">' + flR(0, 0, 312, 42, "fbx") + flT(8, 25, "GPU " + gi, "m");
      s += bar(56, 9, frac, idx(g), lora ? "fpd" : "facc", lora ? "fpu" : "facs");
      if (moe)
        s += bar(162, 9, efrac, eidx(g), lora && !me.experts ? "fpe" : "facc", lora && !me.experts ? "fpl" : "facs");
      if (lora) s += flR(272, 9, 12, 24, "facc");
      s += "</g>";
    });
  });
  var ly = y0 + nodes.length * (nh + 10) + 6;
  s +=
    '<g transform="translate(334,' +
    ly +
    ')">' +
    flR(0, 0, 12, 10, lora ? "fpd" : "facc") +
    flT(18, 9, lora ? "weights (frozen)" : "weights (trained)", "s") +
    (moe
      ? flR(150, 0, 12, 10, lora && !me.experts ? "fpe" : "facc") +
        flT(168, 9, "experts" + (lora && !me.experts ? " (frozen)" : ""), "s")
      : "") +
    (lora ? flR(260, 0, 12, 10, "facc") + flT(278, 9, "LoRA r" + me.r, "s") : "") +
    "</g>";
  var fy = 145,
    cnt = W > 1 ? nodes.length * gpus.length : 1;
  for (var i = 0; i < cnt; i++) {
    var ty = y0 + (i >= gpus.length ? nh + 10 : 0) + 16 + (i % gpus.length) * gh + 21;
    s +=
      '<path d="M260 ' + fy + " C292 " + fy + " 290 " + ty + " 330 " + ty + '" class="fteals" marker-end="url(#fla)"/>';
  }
  s += flA("M664 150 H714", true);
  /* the step loop */
  var steps = Number(t.steps) || 1,
    wf = Math.min(1, Math.max(0, (Number(t.warmup) || 0) / steps)),
    pts = [];
  for (var k = 0; k <= 24; k++) {
    var u = k / 24,
      v = u < wf ? u / wf : wf >= 1 ? 1 : 0.5 * (1 + Math.cos((Math.PI * (u - wf)) / (1 - wf)));
    pts.push((-44 + 88 * u).toFixed(1) + "," + (26 - 46 * v).toFixed(1));
  }
  s +=
    '<g transform="translate(905,150)"><circle r="80" class="fring0"/>' +
    '<path d="M0 -80 A80 80 0 0 1 80 0" class="fring" marker-end="url(#flring)"/><path d="M80 0 A80 80 0 0 1 0 80" class="fring"/><path d="M0 80 A80 80 0 0 1 -80 0" class="fring"/><path d="M-80 0 A80 80 0 0 1 0 -80" class="fring"/>' +
    '<polyline points="' +
    pts.join(" ") +
    '" class="fcurve"/><line x1="-46" y1="28" x2="48" y2="28" class="fln2"/>' +
    flT(0, -32, "lr " + flLr(t.lr), "m", "middle") +
    flT(0, 44, (t.warmup ? "warm-up " + flN(t.warmup) + ", " : "") + "cosine", "s", "middle") +
    flT(0, 58, flN(t.steps) + " steps", "m", "middle") +
    flR(-50, -128, 100, 26, "facc") +
    flT(0, -110, "1 Forward", "t w", "middle") +
    flR(96, -13, 70, 26, "fbx") +
    flT(131, 5, "2 Loss", "t", "middle") +
    flR(-50, 100, 100, 26, "fbx") +
    flT(0, 118, "3 Backward", "t", "middle") +
    flR(-180, -13, 82, 26, "fbx") +
    flT(-139, 5, "4 Update", "t", "middle") +
    flT(
      0,
      -136,
      (d.dtype === "bfloat16" ? "bf16" : d.dtype) + (di.act_ckpt ? " · activation checkpointing" : ""),
      "s",
      "middle",
    ) +
    flT(131, 30, "cross-entropy on", "s", "middle") +
    flT(131, 44, da.loss_on === "all" ? "every token" : "answer tokens", "s", "middle") +
    (moe ? flT(131, 58, "+ balance × " + (d.moe || {}).aux, "m", "middle") : "") +
    flT(
      0,
      142,
      (lora ? "gradients for LoRA only" : "gradients for every weight") + " · clip " + t.clip,
      "s",
      "middle",
    ) +
    flT(-139, 30, "AdamW", "m", "middle") +
    flT(-139, 44, "decay " + t.weight_decay, "m", "middle") +
    "</g>";
  /* what it writes */
  var ev = t.eval_steps > 0 && da.val;
  s +=
    '<g transform="translate(1110,30)">' +
    (ev ? flR(0, 0, 260, 74, "fgrs") : flR(0, 0, 260, 74, "fbx", ' stroke-dasharray="4 3"')) +
    '<g transform="translate(12,14)">' +
    flR(0, 0, 40, 46, "fbx") +
    '<path d="M8 34 L16 24 L24 28 L32 14" class="fgline"/></g>' +
    (ev
      ? flT(62, 26, "Evaluate every " + flN(t.eval_steps) + " steps", "t") +
        flT(62, 44, "on the validation split", "s") +
        flT(
          62,
          60,
          t.target_eval_loss != null
            ? "stops early at eval loss " + t.target_eval_loss
            : "loss · accuracy · perplexity",
          "m",
        )
      : flT(62, 30, "No evaluation while training", "t") +
        flT(62, 48, da.val ? "eval_steps is 0" : "no validation split", "s")) +
    "</g>";
  s +=
    '<g transform="translate(1110,118)">' +
    (ck.on ? flR(0, 0, 260, 62, "fbx") : flR(0, 0, 260, 62, "fbx", ' stroke-dasharray="4 3"')) +
    '<g transform="translate(14,13)">' +
    flR(0, 0, 30, 36, "facs") +
    flR(6, 0, 18, 12, "fbx") +
    "</g>" +
    (ck.on
      ? flT(56, 28, "Checkpoint every " + flN(ck.every) + " steps", "t") +
        flT(56, 46, "newest " + ck.keep + " kept · resumable", "m")
      : flT(56, 28, "No checkpoints", "t") + flT(56, 46, "a stopped run starts over", "m")) +
    "</g>";
  s +=
    '<g transform="translate(1110,194)">' +
    flR(0, 0, 260, 62, "fbx") +
    flR(16, 16, 12, 30, "facc") +
    flR(30, 16, 12, 30, lora ? "facs" : "facc") +
    (lora
      ? flT(56, 28, "At the end: adapter", "t") +
        flT(56, 46, "PEFT format" + ((d.log || {}).adapter ? " → MLflow" : ""), "m")
      : flT(56, 28, "At the end: full weights", "t") + flT(56, 46, "in the checkpoint folder", "m")) +
    "</g>";
  s +=
    '<g transform="translate(1110,270)">' +
    flR(0, 0, 260, 46, "fbx", ' stroke-dasharray="4 3"') +
    flT(14, 20, "Then: chat, benchmark, register", "t") +
    flT(14, 36, "from this job's panel", "m") +
    "</g>";
  s +=
    '<g class="fa"><path d="M962 92 C1030 70 1060 67 1104 67" marker-end="url(#fla)"/><path d="M1072 150 H1104" marker-end="url(#fla)"/><path d="M962 208 C1030 222 1060 225 1104 225" marker-end="url(#fla)"/></g>';
  var bottom = Math.max(340, ly + 30);
  var inside = flModel(m, me, bottom);
  return flSvg(
    bottom + inside.h,
    s + inside.s,
    "How a training step of this job runs, and the layers of " + flModelName(m),
  );
}
/* the inside of the model, from its config.json */
function flModel(m, me, y) {
  var s = '<line x1="30" y1="' + (y + 6) + '" x2="1370" y2="' + (y + 6) + '" class="fln2"/>';
  if (!m.layers) {
    return {
      s:
        s +
        flT(30, y + 34, "Inside the model", "k") +
        flT(30, y + 58, "The layers are drawn from the model's config.json, which is not readable from here.", "s"),
      h: 76,
    };
  }
  var moe = flIsMoe(m),
    lora = me && me.lora,
    tg = (me && me.targets) || ["auto"],
    all = tg.indexOf("auto") >= 0 || tg.indexOf("all-linear") >= 0;
  var onAttn =
      lora &&
      (all ||
        tg.some(function (x) {
          return /q_proj|k_proj|v_proj|o_proj|qkv|attn/.test(x);
        })),
    onMlp =
      lora &&
      (all ||
        tg.some(function (x) {
          return /gate|up_proj|down_proj|mlp|fc/.test(x);
        }));
  var Y = y + 48;
  s += flT(30, y + 32, "Inside the model · " + flModelName(m) + (m.type ? " (" + m.type + ")" : ""), "k");
  var x = 30;
  if (m.multimodal) {
    s +=
      '<g transform="translate(' +
      x +
      "," +
      (Y + 10) +
      ')">' +
      flR(0, 0, 96, 52, "ftl0b") +
      flT(48, 22, (m.encoders || ["media"]).join(" + ") + " encoder", "t", "middle") +
      flT(48, 40, me && (me.encoders || []).length ? "with LoRA" : "frozen", "m", "middle") +
      "</g>";
    s += flA("M" + (x + 98) + " " + (Y + 36) + " H" + (x + 120));
    x += 124;
  }
  s +=
    '<g transform="translate(' +
    x +
    "," +
    Y +
    ')" class="mono10">' +
    flR(0, 0, 34, 20, "fgr0") +
    flT(17, 14, "872", "", "middle") +
    flR(0, 24, 34, 20, "facs") +
    flT(17, 38, "5264", "", "middle") +
    flR(0, 48, 34, 20, "facs") +
    flT(17, 62, "…", "", "middle") +
    flT(17, 88, "tokens", "s", "middle") +
    "</g>";
  s += flA("M" + (x + 40) + " " + (Y + 34) + " H" + (x + 66));
  x += 70;
  s +=
    '<g transform="translate(' +
    x +
    "," +
    Y +
    ')">' +
    flR(0, 0, 86, 68, "fpu") +
    flT(43, 30, "Embed", "t", "middle") +
    flT(43, 48, m.hidden ? flN(m.hidden) + " wide" : "", "m", "middle") +
    "</g>";
  s += flA("M" + (x + 90) + " " + (Y + 34) + " H" + (x + 114));
  x += 118;
  var bw = 1122 - x + (m.multimodal ? 0 : 0),
    end = 1370 - 226,
    bx = x;
  bw = end - bx - 30;
  s +=
    '<g transform="translate(' +
    bx +
    "," +
    (Y - 12) +
    ')">' +
    flR(0, 0, bw, 104, "fgr", ' stroke-dasharray="4 3"') +
    flT(bw - 8, 16, "× " + m.layers + " layers", "m", "end");
  var gq = m.kv_heads && m.heads && m.kv_heads < m.heads;
  s +=
    '<g transform="translate(14,22)">' +
    flR(0, 0, 190, 68, "fpu") +
    flT(10, 20, "Attention", "t") +
    flT(10, 38, gq ? "grouped-query" : "multi-head", "m") +
    flT(10, 54, (m.heads ? m.heads + " query" + (m.kv_heads ? " / " + m.kv_heads + " KV" : "") : "") + " · RoPE", "m") +
    (onAttn ? flR(164, 10, 16, 48, "facc") : "") +
    "</g>";
  s += flA("M208 56 H236");
  if (moe) {
    s +=
      '<g transform="translate(240,22)"><path d="M34 0 L68 34 L34 68 L0 34Z" class="fpbx"/>' +
      flT(34, 38, "Router", "t", "middle") +
      "</g>" +
      flT(274, 100, me && me.freeze_router ? "frozen" : "", "s", "middle");
    s +=
      '<g class="fpa"><path d="M308 56 C330 56 330 32 350 32"/><path d="M308 56 C330 56 330 48 350 48"/><path d="M308 56 C330 56 330 64 350 64"/><path d="M308 56 C330 56 330 80 350 80"/></g>';
    var E = Math.min(m.experts, 128),
      cols = 16,
      rows = Math.ceil(E / cols),
      cw = 13,
      chh = Math.min(8, Math.floor(58 / rows)),
      pick = {},
      seed = 7;
    for (var p = 0; p < Math.min(m.top_k, E); p++) {
      seed = (seed * 37 + 11) % E;
      while (pick[seed]) seed = (seed + 1) % E;
      pick[seed] = 1;
    }
    s +=
      '<g transform="translate(354,22)">' +
      flR(0, 0, cols * cw + 8, 68, "fpl") +
      '<g transform="translate(4,' +
      (((68 - rows * (chh + 1)) / 2) | 0) +
      ')">';
    for (var e = 0; e < E; e++)
      s += flR((e % cols) * cw, Math.floor(e / cols) * (chh + 1), cw - 2, chh, pick[e] ? "fpd" : "fbx");
    s += "</g>" + (me && me.lora && me.experts ? flR(cols * cw + 10, 4, 8, 60, "facc") : "") + "</g>";
    var tx = 354 + cols * cw + 28;
    s +=
      flT(tx, 40, flN(m.experts) + " experts" + (m.experts > 128 ? " (128 drawn)" : ""), "m") +
      flT(tx, 56, m.top_k + " used per token", "m") +
      (m.shared_experts ? flT(tx, 72, "+ " + m.shared_experts + " shared", "m") : "");
    s += flA("M" + (tx + 118) + " 56 H" + (tx + 142));
    s +=
      '<g transform="translate(' +
      (tx + 146) +
      ',22)"><circle cx="34" cy="34" r="30" class="fpbx"/>' +
      flT(34, 32, "weighted", "t", "middle") +
      flT(34, 46, "sum", "t", "middle") +
      "</g>";
  } else {
    s +=
      '<g transform="translate(240,22)">' +
      flR(0, 0, 200, 68, "fpu") +
      flT(10, 20, "Feed-forward", "t") +
      flT(10, 38, "dense", "m") +
      flT(10, 54, m.ffn ? flN(m.ffn) + " wide" : "", "m") +
      (onMlp ? flR(174, 10, 16, 48, "facc") : "") +
      "</g>";
  }
  s += "</g>";
  var hx = bx + bw + 4;
  s += flA("M" + hx + " " + (Y + 34) + " H" + (hx + 24));
  s +=
    '<g transform="translate(' +
    (hx + 28) +
    "," +
    Y +
    ')">' +
    flR(0, 0, 100, 68, "fpu") +
    flT(50, 30, "LM head", "t", "middle") +
    flT(50, 48, m.vocab ? flN(m.vocab) + " scores" : "", "m", "middle") +
    "</g>";
  s += flA("M" + (hx + 132) + " " + (Y + 34) + " H" + (hx + 156));
  s +=
    '<g transform="translate(' +
    (hx + 160) +
    "," +
    (Y + 8) +
    ')">' +
    flR(0, 0, 60, 52, "fbx") +
    flT(30, 24, "Next", "t", "middle") +
    flT(30, 40, "token", "t", "middle") +
    "</g>";
  s += flT(
    30,
    Y + 122,
    (lora ? "Blue marks where LoRA adapters sit. " : "") +
      (moe
        ? "Each token goes through " + m.top_k + " of " + flN(m.experts) + " experts in every layer."
        : "A dense model: every layer runs in full for every token."),
    "s",
  );
  return { s: s, h: Y + 140 - y };
}

/* ---------- data preparation ---------- */
var FL_TPL = {
  chatml: ["<|im_start|>user", "<|im_start|>assistant"],
  sharegpt: ["human:", "gpt:"],
  alpaca: ["### Instruction:", "### Response:"],
  dolly: ["### Instruction:", "### Response:"],
  prompt_completion: ["prompt:", "completion:"],
  qa: ["question:", "answer:"],
  plaintext: ["text", ""],
  reasoning: ["<|im_start|>user", "<think> … </think> answer"],
  tool_calling: ["user + tools", "tool call / answer"],
  scored_response: ["prompt", "response + score"],
};
function flTok(d, r) {
  var da = d.data || {},
    m = d.model || {},
    tp = FL_TPL[da.format] || FL_TPL.chatml,
    plain = da.format === "plaintext",
    s = "";
  s +=
    '<g transform="translate(40,40)"><path d="M16 0 H70 L80 10 V80 H16Z" class="fbx"/><path d="M8 8 H62 L72 18 V88 H8Z" class="fbx"/><path d="M0 16 H54 L64 26 V96 H0Z" class="fbx"/>';
  for (var i = 0; i < 4; i++)
    s += '<line x1="10" x2="54" y1="' + (42 + i * 12) + '" y2="' + (42 + i * 12) + '" class="fln2"/>';
  s +=
    flT(36, 122, "Your rows", "t", "middle") +
    flT(36, 138, flCut(da.train || "JSON lines", 22), "s", "middle") +
    flT(36, 154, da.format || "", "m", "middle") +
    "</g>";
  s += flA("M140 90 H200");
  s +=
    '<g transform="translate(210,40)">' +
    flR(0, 0, 200, 40, "fgr") +
    flT(8, 16, tp[0], "m") +
    flT(8, 32, "How do I reset my…", "s") +
    (plain ? "" : flR(0, 50, 200, 40, "facs0") + flT(8, 66, tp[1], "m") + flT(8, 82, "Open Settings, then…", "s")) +
    flT(100, 118, plain ? "Plain text" : "Chat template", "t", "middle") +
    flT(100, 134, plain ? "rows used as they are" : "the model's own format", "s", "middle") +
    "</g>";
  s += flA("M420 90 H470", true);
  s += '<g transform="translate(480,58)" class="mono10">';
  [
    ["151644", "872", "4340", "653"],
    ["151644", "77091", "5264", "…"],
  ].forEach(function (row, ri) {
    row.forEach(function (v, ci) {
      s += flR(ci * 44, ri * 30, 40, 22, ri ? "facs" : "fgr0") + flT(ci * 44 + 20, ri * 30 + 15, v, "", "middle");
    });
  });
  s +=
    "</g>" +
    flT(566, 140, "Tokenize", "t", "middle") +
    flT(566, 156, flModelName(m) + " tokenizer", "s", "middle") +
    (m.vocab ? flT(566, 172, "vocabulary " + flN(m.vocab), "s", "middle") : "");
  s += flA("M664 90 H714");
  s += '<g transform="translate(724,52)">' + flT(0, -8, "one " + flN(da.seq_len) + "-token row", "m");
  var segs = plain
    ? [["facc", 320]]
    : da.packing
      ? [
          ["fhat", 40],
          ["facc", 64],
          ["fhat", 24],
          ["facc", 80],
          ["fhat", 30],
          ["facc", 50],
          ["fbx", 22],
        ]
      : [
          ["fhat", 70],
          ["facc", 130],
          ["fbx", 130],
        ];
  var sx = 4;
  s += flR(0, 0, 338, 30, "fbx");
  segs.forEach(function (g) {
    s += flR(sx, 4, g[1] - 2, 22, g[0]);
    sx += g[1];
  });
  if (!plain)
    s +=
      flR(0, 44, 10, 10, "fhat") +
      flT(16, 53, da.loss_on === "all" ? "prompt: learned too" : "prompt: no loss", "s") +
      flR(130, 44, 10, 10, "facc") +
      flT(146, 53, "answer: learned", "s");
  s +=
    flT(169, 90, da.packing ? "Mask and pack" : "Mask and pad", "t", "middle") +
    flT(169, 106, da.packing ? "several conversations per row" : "one conversation per row, padded", "s", "middle") +
    "</g>";
  s += flA("M1072 90 H1112");
  s +=
    '<g transform="translate(1122,40)"><ellipse cx="44" cy="84" rx="42" ry="10" class="fgr0"/>' +
    flR(2, 10, 84, 74, "fgr0") +
    '<ellipse cx="44" cy="10" rx="42" ry="10" class="fbx"/>' +
    flT(44, 118, "Write Parquet", "t", "middle") +
    flT(44, 134, "input_ids, labels", "s", "middle") +
    flT(44, 150, da.val ? "train and validation" : "train only", "s", "middle") +
    "</g>";
  s +=
    flA("M1214 90 H1240") +
    '<g transform="translate(1246,72)">' +
    flR(0, 0, 120, 36, "fgrs") +
    flT(60, 23, "Ready to train", "t", "middle") +
    "</g>";
  var note =
    ((da.modalities || []).some(function (x) {
      return x !== "text";
    })
      ? "Pictures, video and audio are not tokenized here: their places are marked and they are read while training. "
      : "") +
    "Runs on CPU with " +
    flN(da.workers) +
    " Ray workers; no GPU is used.";
  s += flT(40, 232, note, "s");
  return flSvg(248, s, "How this data preparation job turns rows into training data");
}

/* ---------- benchmark ---------- */
var FL_TASK = {
  mmlu: ["four choices, no writing", "the most likely letter", "choice"],
  arc_challenge: ["four choices", "the most likely answer", "choice"],
  arc_easy: ["four choices", "the most likely answer", "choice"],
  hellaswag: ["four endings", "the most likely ending", "choice"],
  winogrande: ["two options", "the more likely one", "choice"],
  truthfulqa_mc2: ["several true/false answers", "probability on true ones", "choice"],
  gsm8k: ["writes the working", "final number must match", "exact"],
  humaneval: ["writes a function", "hidden tests must pass", "code"],
  mbpp: ["writes a function", "tests must pass", "code"],
  ifeval: ["follows instructions", "each rule checked", "exact"],
};
function flEval(d, r) {
  var s = "",
    tasks = (d.tasks || []).slice(),
    more = 0;
  if (!tasks.length) tasks = ["(the default tasks)"];
  if (tasks.length > 5) {
    more = tasks.length - 5;
    tasks = tasks.slice(0, 5);
  }
  var base = !d.skip_base,
    run = d.run,
    mName = d.model && d.model.name ? d.model.name : "Base model";
  s += flT(330, 24, "Tasks and how each is scored", "k");
  var ly = 60;
  if (base)
    s +=
      '<g transform="translate(40,' +
      ly +
      ')">' +
      flR(0, 0, 200, 40, "fpu") +
      flT(12, 25, flCut(run ? "Base model of the run" : mName, 26), "t") +
      "</g>";
  if (run)
    s +=
      '<g transform="translate(40,' +
      (ly + (base ? 56 : 0)) +
      ')">' +
      flR(0, 0, 200, 40, "fpu") +
      flT(12, 25, "+ " + flCut((r.run && r.run.name) || r.name || "your adapter", 22), "t") +
      flR(172, 8, 14, 24, "facc") +
      "</g>";
  s += flT(140, ly + (base && run ? 122 : 66), run && base ? "same questions, same seed" : "", "s", "middle");
  var rows = tasks.length + (d.judge ? 1 : 0);
  tasks.forEach(function (tn, i) {
    var y = 40 + i * 66,
      k = FL_TASK[tn] || FL_TASK[String(tn).split("_")[0]] || ["lm-eval task", "scored by its own rule", "exact"];
    s +=
      '<path d="M244 ' +
      (ly + 20) +
      " C290 " +
      (ly + 20) +
      " 290 " +
      (y + 30) +
      " 326 " +
      (y + 30) +
      '" class="fa" marker-end="url(#fla)"/>';
    s +=
      '<g transform="translate(330,' +
      y +
      ')">' +
      flR(0, 0, 440, 58, "fbx") +
      flT(12, 20, flCut(tn, 34) + (d.shots != null ? " · " + d.shots + "-shot" : ""), "t") +
      flT(12, 38, k[0], "s") +
      flT(12, 52, k[1], "s");
    if (k[2] === "choice")
      s +=
        flT(232, 16, "A", "m") +
        flR(246, 8, 60, 8, "fgr0") +
        flT(232, 30, "B", "m") +
        flR(246, 22, 150, 8, "facc") +
        flT(232, 44, "C", "m") +
        flR(246, 36, 40, 8, "fgr0") +
        flT(404, 30, "✓", "m");
    else if (k[2] === "code")
      s +=
        flR(232, 10, 120, 36, "fgr") +
        flT(240, 26, "def f(x):", "m") +
        flT(240, 40, "  return …", "m") +
        flT(362, 32, "tests ✓", "m");
    else
      s +=
        flR(232, 10, 120, 36, "fgr") +
        flT(240, 26, "… 6 × 7 =", "m") +
        flT(240, 40, "answer: 42", "m") +
        flT(366, 32, "= 42 ✓", "m");
    s += "</g>";
  });
  if (more) s += flT(330, 40 + tasks.length * 66 + 12, "+ " + more + " more tasks", "s");
  if (d.judge) {
    var jy = 40 + tasks.length * 66 + (more ? 24 : 0);
    s +=
      '<g transform="translate(330,' +
      jy +
      ')">' +
      flR(0, 0, 440, 50, "fbx", ' stroke-dasharray="4 3"') +
      flT(12, 22, "LLM judge", "t") +
      flT(12, 40, "your questions + a rubric, scored 1–10", "s") +
      "</g>";
  }
  var h = Math.max(200, 40 + rows * 66 + (more ? 30 : 0) + 10);
  s += flA("M780 " + ((h / 2) | 0) + " H820", true);
  var bars = Math.min(tasks.length, 4),
    bw = 420 / bars;
  s +=
    '<g transform="translate(830,40)">' +
    flR(0, 0, 530, h - 44, "fbx") +
    flT(14, 24, "Report in MLflow", "t") +
    flT(
      14,
      42,
      "per task: " +
        (base && run ? "base and adapter side by side, " : "") +
        "with 95% intervals" +
        (d.samples ? " and the answers kept" : ""),
      "s",
    );
  for (var b = 0; b < bars; b++) {
    var bx = 50 + b * bw,
      H = h - 160,
      hh = [0.55, 0.62, 0.48, 0.58][b] * H,
      ha = hh * 1.12;
    if (base && run) {
      s += flR(bx, h - 90 - hh, 26, hh, "fgr0") + flR(bx + 30, h - 90 - ha, 26, ha, "facc");
    } else s += flR(bx + 14, h - 90 - hh, 28, hh, "facc");
    s += flT(bx + 28, h - 74, flCut(tasks[b], 12), "m", "middle");
  }
  s +=
    '<line x1="40" x2="500" y1="' +
    (h - 90) +
    '" y2="' +
    (h - 90) +
    '" class="fln2"/>' +
    flT(14, h - 56, "The bars show the shape of the report. The real scores are in MLflow.", "s") +
    "</g>";
  s += flT(
    40,
    h - 4,
    (d.gpus > 1 ? d.gpus + " GPUs" : "1 GPU") +
      (d.limit ? " · " + d.limit + " questions per task" : " · every question") +
      (d.four_bit ? " · 4-bit weights" : "") +
      (d.dtype && d.dtype !== "bfloat16" ? " · " + d.dtype : ""),
    "s",
  );
  return flSvg(h + 8, s, "How this benchmark job scores the model");
}

/* ---------- chat server ---------- */
var FL_ENG = { ray: "Ray Serve", vllm: "vLLM", transformers: "Transformers", auto: "engine picked at start" };
function flServe(d, r) {
  var m = d.model || {},
    moe = flIsMoe(m),
    tp = Math.max(1, d.tp || 1),
    rep = Math.max(1, d.replicas || 1),
    paged = d.engine === "vllm",
    s = "";
  s +=
    '<g transform="translate(40,70)"><path d="M0 0 H176 V52 H40 L24 68 L24 52 H0Z" class="fgr"/>' +
    flT(12, 22, "How do I reset my", "s") +
    flT(12, 38, "password?", "s") +
    flT(88, 96, "Your question", "t", "middle") +
    flT(88, 112, "chat window or API", "s", "middle") +
    "</g>";
  s += flA("M232 100 H284");
  var showRep = Math.min(rep, 2),
    showG = Math.min(tp, 4),
    gw = Math.min(200, (420 - (showG - 1) * 10) / showG),
    repH = 92,
    bh = 36 + showRep * (repH + 10) + (paged ? 70 : 10);
  s +=
    '<g transform="translate(290,24)">' +
    flR(0, 0, 460, bh, "fgr") +
    flT(
      10,
      18,
      (FL_ENG[d.engine] || d.engine || "Ray Serve") +
        (d.nodes > 1 ? " · " + d.nodes + " nodes" : "") +
        (rep > 1 ? " · " + rep + " copies" : ""),
      "m",
    );
  for (var c = 0; c < showRep; c++) {
    var cy = 30 + c * (repH + 10);
    if (rep > 1) s += flT(450, cy + 7, "copy " + (c === 1 && rep > 2 ? rep : c + 1), "m", "end");
    for (var g = 0; g < showG; g++) {
      var gx = 10 + g * (gw + 10),
        gi = g === showG - 1 && tp > showG ? tp - 1 : g;
      s +=
        '<g transform="translate(' +
        gx +
        "," +
        (cy + 12) +
        ')">' +
        flR(0, 0, gw, repH - 14, "fbx") +
        flT(6, 14, "GPU " + gi, "m");
      var f = 1 / tp,
        pw = Math.max(4, (gw - 16) * f),
        px = 8 + Math.min(gw - 16 - pw, (gw - 16) * f * gi);
      s +=
        flR(8, 22, gw - 16, 26, "fpu") +
        flR(px.toFixed(1), 22, pw.toFixed(1), 26, "fpd") +
        (r.run || d.run ? flR(8, 52, gw - 16, 6, "facc") : "") +
        flT(6, 72, flCut(tp > 1 ? "1/" + tp + " of each layer" : "the whole model", Math.floor(gw / 6)), "s") +
        "</g>";
    }
    if (tp > showG) s += flT(10 + (showG - 1) * (gw + 10) - 6, cy + 50, "…", "t", "end");
  }
  if (paged) {
    var ky = 36 + showRep * (repH + 10);
    s += flT(
      10,
      ky + 4,
      "KV cache, paged" + (d.max_len ? " · up to " + flN(d.max_len) + " tokens per conversation" : ""),
      "m",
    );
    for (var k = 0; k < 52; k++)
      s += flR(
        10 + (k % 26) * 17,
        ky + 12 + Math.floor(k / 26) * 17,
        14,
        14,
        k < 11 ? "facc" : k < 14 ? "facs" : "fbx",
      );
  }
  s += "</g>";
  var sumL =
    (tp > 1 ? "each layer split over " + tp + " GPUs" : "one GPU per copy") +
    (moe ? " · " + m.top_k + " of " + flN(m.experts) + " experts per token" : "") +
    (d.four_bit ? " · 4-bit" : "");
  s += flT(520, bh + 42, sumL, "s", "middle");
  s += flA("M756 100 H806", true);
  s +=
    '<g transform="translate(812,60)">' +
    flT(0, -8, "one request over time →", "m") +
    flR(0, 0, 150, 44, "facc") +
    flT(75, 20, "Prefill", "t w", "middle") +
    flT(75, 36, "the whole prompt at once", "s w", "middle");
  for (var q = 0; q < 12; q++) s += flR(158 + q * 16, 8, 12, 28, q < 9 ? "facc" : "fbx");
  s +=
    flT(75, 62, "fills the KV cache", "s", "middle") +
    flT(254, 62, "Decode", "t", "middle") +
    flT(254, 78, "one token per step", "s", "middle") +
    (d.cap ? flT(254, 94, "answers up to " + flN(d.cap) + " tokens", "s", "middle") : "") +
    flT(
      0,
      122,
      paged || d.engine === "ray"
        ? "Other requests share every decode step (continuous batching)."
        : "One request at a time.",
      "s",
    ) +
    "</g>";
  s += flA("M1170 100 H1212");
  s +=
    '<g transform="translate(1218,70)"><path d="M0 0 H150 V52 H140 L124 68 L124 52 H0Z" class="facs0"/>' +
    flT(10, 22, "Open Settings, then", "s") +
    flT(10, 38, "Security, and…", "s") +
    flT(75, 96, "Streams back", "t", "middle") +
    flT(75, 112, "text appears as it is made", "s", "middle") +
    "</g>";
  if (d.run)
    s +=
      '<g transform="translate(40,' +
      (bh - 20) +
      ')">' +
      flR(0, 0, 176, 40, "fpu") +
      flR(150, 8, 14, 24, "facc") +
      flT(10, 25, flCut("+ " + ((r.run && r.run.name) || "your adapter"), 20), "t") +
      "</g>" +
      flT(128, bh + 38, d.checkpoint ? "step " + d.checkpoint + " of the run" : "the final adapter", "s", "middle");
  return flSvg(Math.max(bh + 70, 220), s, "How this chat server answers a question");
}

function flHead(d, r) {
  var m = d.model || {},
    b = [],
    me = d.method || {};
  if (d.kind === "train") {
    b.push(me.lora ? (me.qlora ? "QLoRA" : "LoRA") + " r" + me.r : "Full fine-tuning");
    if (m.name) b.push(m.name + (flIsMoe(m) ? " (mixture of experts)" : m.layers ? " (dense)" : ""));
    var W = Math.max(1, r.nodes || 1) * Math.max(1, GPN || 1);
    b.push((r.nodes || 1) + " node" + ((r.nodes || 1) === 1 ? "" : "s") + ", " + W + " GPU" + (W === 1 ? "" : "s"));
    b.push(((d.dist || {}).strategy || "").toUpperCase());
  } else if (d.kind === "tokenize") {
    b.push("CPU only");
    if (m.name) b.push(m.name + " tokenizer");
    b.push(flN((d.data || {}).seq_len) + " tokens per row");
  } else if (d.kind === "eval") {
    b.push(d.skip_base || !d.run ? "one model" : "base and adapter");
    if (m.name) b.push(m.name);
    b.push((d.tasks || []).length + " task" + ((d.tasks || []).length === 1 ? "" : "s"));
  } else if (d.kind === "serve") {
    b.push(FL_ENG[d.engine] || d.engine);
    if (m.name) b.push(m.name);
    if (d.run) b.push("with an adapter");
  }
  if (d.recipe) b.push(d.recipe);
  return b.filter(Boolean);
}
var FL_TITLE = { train: "Training", tokenize: "Data preparation", eval: "Benchmark", serve: "Endpoint" };
function flBody(d, r) {
  if (!d) return '<p class="muted">Reading the job\'s settings …</p>';
  if (d.unknown)
    return (
      '<div class="flcard"><p class="flnone">The drawing needs this job\'s settings, and ' +
      esc(d.unknown) +
      ".</p></div>"
    );
  var svg =
    d.kind === "train"
      ? flTrain(d, r)
      : d.kind === "tokenize"
        ? flTok(d, r)
        : d.kind === "eval"
          ? flEval(d, r)
          : d.kind === "serve"
            ? flServe(d, r)
            : "";
  return (
    '<div class="flcard"><div class="flh"><b>' +
    FL_TITLE[d.kind] +
    "</b><span>" +
    esc(flHead(d, r).join(" · ")) +
    "</span></div>" +
    svg +
    "</div>"
  );
}
function flCanDraw(r) {
  return !!r && /^(train|tokenize|eval|serve)$/.test(r.k);
}
function flOpen(id) {
  var r = jrow(id);
  if (!flCanDraw(r)) return;
  FL.job = id;
  FL.back = document.activeElement;
  document.body.classList.add("flowon");
  flPaint();
  $("#content").scrollTop = 0;
  var bk = $("#flback");
  if (bk) bk.focus();
  if (!FL.data[id])
    api("api/flow?job=" + id + "&kind=" + r.k, { headers: { "X-Requested-With": "bhaskera" } })
      .then(function (x) {
        FL.data[id] = x.j || { kind: r.k, unknown: "the page could not read them" };
        if (FL.job === id) flPaint();
      })
      .catch(function () {
        FL.data[id] = { kind: r.k, unknown: "the page could not reach the hub" };
        if (FL.job === id) flPaint();
      });
}
function flPaint() {
  var r = jrow(FL.job),
    v = $("#flowv");
  if (!v || !r) return;
  v.innerHTML =
    '<div class="flbar"><button type="button" class="xbtn x2" id="flback">' +
    ic("chevl") +
    "Jobs</button><div><h1>How it runs</h1><p>" +
    esc(r.name) +
    ' · <span class="mono">#' +
    r.id +
    "</span></p></div></div>" +
    flBody(FL.data[FL.job], r);
}
function flClose() {
  if (FL.job == null) return;
  var id = FL.job;
  FL.job = null;
  document.body.classList.remove("flowon");
  var v = $("#flowv");
  if (v) v.innerHTML = "";
  if (JS.sel !== id) jselect(id);
  else drawPanel();
  setTimeout(function () {
    var b = $("#panel [data-flow]");
    if (b) b.focus();
  }, 50);
}
document.addEventListener("click", function (e) {
  var t = e.target;
  if (!t || !t.closest) return;
  var b = t.closest("[data-flow]");
  if (b) {
    flOpen(Number(b.getAttribute("data-flow")));
    return;
  }
  if (t.closest("#flback")) flClose();
});
document.addEventListener(
  "keydown",
  function (e) {
    if (e.key === "Escape" && FL.job != null && !document.querySelector("dialog[open]") && !popFor) {
      e.stopImmediatePropagation();
      flClose();
    }
  },
  true,
);
window.addEventListener("xroute", function () {
  if (FL.job != null && routeName() !== "home") {
    FL.job = null;
    document.body.classList.remove("flowon");
  }
});
