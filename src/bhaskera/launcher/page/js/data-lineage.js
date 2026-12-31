/* ---- datasets made from other datasets (cleaned, split, tokenized) are listed under the one they came from ----
   Each step records where its data came from (source.from). In the plain list the made-from datasets are folded
   under their original, behind "N made from it"; a search, tab or source filter shows every match on its own. */
var DATA_OPEN = {}; /* originals the user unfolded, by name */
function trimSlash(p) {
  return String(p || "").replace(/\/+$/, "");
}
function isInside(path, folder) {
  return path === folder || path.indexOf(folder + "/") === 0;
}
function parentByPath(d, ds) {
  /* the dataset whose files a version of d was made from */
  var froms = d.versions
    .map(function (v) {
      return trimSlash(v.source && v.source.from);
    })
    .filter(Boolean);
  var found = "";
  froms.forEach(function (from) {
    ds.forEach(function (o) {
      if (found || o === d) return;
      o.versions.forEach(function (ov) {
        if (!found && ov.path && isInside(from, trimSlash(ov.path))) found = o.name;
      });
    });
  });
  return found;
}
function parentByName(d, ds) {
  /* older tokenized entries record no source: their name starts with the name of the data they were made from */
  if (!d.versions.length || d.versions[0].kind !== "tokenized") return "";
  var best = "";
  ds.forEach(function (o) {
    var raw = o.versions.length && o.versions[0].kind !== "tokenized";
    if (raw && o !== d && d.name.indexOf(o.name + "-") === 0 && o.name.length > best.length) best = o.name;
  });
  return best;
}
function rootOf(name, parent) {
  /* the original at the top of the chain; a loop (should not happen) stops at the start */
  var seen = {},
    at = name;
  while (parent[at] && !seen[at]) {
    seen[at] = true;
    at = parent[at];
  }
  return seen[at] ? name : at;
}
function dataLineage(ds) {
  /* {parent, root, depth, order}: who each dataset was made from, and the list order with children under parents */
  var parent = {},
    kids = {},
    root = {},
    depth = {},
    order = [];
  ds.forEach(function (d) {
    var p = parentByPath(d, ds) || parentByName(d, ds);
    if (p) parent[d.name] = p;
  });
  ds.forEach(function (d) {
    root[d.name] = rootOf(d.name, parent);
    if (parent[d.name] && root[d.name] !== d.name) (kids[parent[d.name]] = kids[parent[d.name]] || []).push(d.name);
  });
  var visit = function (name, level) {
    depth[name] = level;
    order.push(name);
    (kids[name] || []).forEach(function (k) {
      visit(k, level + 1);
    });
  };
  ds.forEach(function (d) {
    if (root[d.name] === d.name) visit(d.name, 0);
  });
  return { parent: parent, root: root, depth: depth, order: order };
}
function madeFromCount(name, lin) {
  return lin.order.filter(function (n) {
    return n !== name && lin.root[n] === name;
  }).length;
}
function plainDataView() {
  var f = RF.d;
  return f.tab === "all" && !f.src.length && !f.q;
}
function arrangeDataHits(hits, ds) {
  /* children right under their parents; in the plain view, folded children are left out */
  var lin = dataLineage(ds),
    place = {};
  lin.order.forEach(function (n, i) {
    place[n] = i;
  });
  var sorted = hits.slice().sort(function (a, b) {
    return place[a.d.name] - place[b.d.name] || a.i - b.i;
  });
  var fold = plainDataView();
  var shown = sorted.filter(function (h) {
    var r = lin.root[h.d.name];
    return !fold || r === h.d.name || DATA_OPEN[r];
  });
  return { hits: shown, lin: lin, fold: fold, links: treeLinks(shown, lin) };
}
var TREE_STEP = 20; /* px between tree levels */
var TREE_FIRST = 11; /* px from the cell edge to the first tree line: under the middle of the chevron */
function treeLinks(rows, lin) {
  /* for each shown row, which tree lines carry on below it (so the last child gets an elbow, not a tee) */
  var links = [];
  rows.forEach(function (h, at) {
    var level = lin.depth[h.d.name] || 0,
      goesOn = {};
    for (var k = 1; k <= level; k++) {
      var next = nextAtOrAbove(rows, lin, at, k);
      goesOn[k] = next === k;
    }
    goesOn.kids = nextAtOrAbove(rows, lin, at, level + 1) === level + 1;
    links.push(goesOn);
  });
  return links;
}
function nextAtOrAbove(rows, lin, at, level) {
  /* depth of the next shown dataset (not the next version of the same one) at this level or higher */
  for (var i = at + 1; i < rows.length; i++) {
    if (rows[i].d === rows[at].d) continue;
    var depth = lin.depth[rows[i].d.name] || 0;
    if (depth <= level) return depth;
  }
  return -1;
}
function treeLine(x, part) {
  /* part: false = the full row height, true = the top half (an elbow), "low" = the bottom half (to a first child) */
  var ink = "linear-gradient(var(--border-strong), var(--border-strong))";
  var y = part === "low" ? "100%" : "0";
  return ink + " " + x + "px " + y + " / 1px " + (part ? "50%" : "100%") + " no-repeat";
}
function treeStyle(level, goesOn, first) {
  /* the guide lines of a made-from row, drawn as backgrounds so they meet across rows */
  var lines = [];
  for (var k = 1; k <= level; k++) {
    var x = TREE_FIRST + TREE_STEP * (k - 1);
    if (k === level && first) lines.push(treeLine(x, !goesOn[k]));
    else if (goesOn[k] || (k === level && !first)) lines.push(treeLine(x, false));
  }
  if (goesOn.kids && first) lines.push(treeLine(TREE_FIRST + TREE_STEP * level, "low"));
  var pad = TREE_FIRST + TREE_STEP * (level - 1);
  return ' style="padding-left:' + pad + "px;background:" + (lines.join(", ") || "none") + '"';
}
function splitLabel(v) {
  /* "split 96 / 2 / 2, seed 0": the shares of the parts, so two splits of one dataset read apart */
  var rows = (v.parts && v.parts.rows) || {},
    counts = [rows.train, rows.validation, rows.test].filter(function (n) {
      return n > 0;
    }),
    total = counts.reduce(function (a, b) {
      return a + b;
    }, 0);
  var shares = total
    ? " " +
      counts
        .map(function (n) {
          return Math.round((100 * n) / total);
        })
        .join(" / ")
    : "";
  var seed = v.source && v.source.seed != null ? ", seed " + v.source.seed : "";
  return "split" + shares + seed;
}
function modelName(path) {
  /* the folder name of a model path: Qwen3-14B, not /home/.../Qwen3-14B */
  return String(path || "")
    .replace(/\/+$/, "")
    .split("/")
    .pop();
}
function tokenizedLabel(v) {
  /* "tokenized, Qwen2.5-72B-Instruct, 4096": the model and length, so tokenizing for two models reads apart */
  var model = modelName(v.tokenizer);
  return ["tokenized", model, v.seq_len].filter(Boolean).join(", ");
}
function stepLabel(d) {
  /* how the latest version of a made-from dataset was made */
  var v = d.versions[0] || {},
    type = v.source && v.source.type;
  if (type === "split") return splitLabel(v);
  if (type === "tokenize" || v.kind === "tokenized") return tokenizedLabel(v);
  if (type === "cleaned") return "cleaned";
  return "";
}
function shortName(name, parent) {
  /* the name without its parent's name in front: the tree already says what it was made from */
  var cut = parent ? name.slice(0, parent.length + 1) : "";
  var rest = name.slice(parent ? parent.length + 1 : 0);
  var joined = cut === parent + "-" || cut === parent + "_";
  return joined && rest ? rest : name;
}
function unsaid(label, shown) {
  /* the parts of a step label the shown name does not already say */
  var lower = shown.toLowerCase();
  return label
    .split(", ")
    .filter(function (part) {
      return part && lower.indexOf(String(part).toLowerCase()) < 0;
    })
    .join(", ");
}
function nameHtml(name, shown) {
  /* a dataset name, cut with … when long; the full name on hover */
  return '<b class="dname" title="' + esc(name) + '">' + esc(shown) + "</b>";
}
function chevronSlot(d, lin, fold) {
  /* an original with made-from datasets gets the open/close chevron; others keep the space so names line up */
  var count = madeFromCount(d.name, lin);
  if (!fold || !count) return '<span class="dslot"></span>';
  var open = !!DATA_OPEN[d.name],
    what = (open ? "Hide the " : "Show the ") + count + " datasets made from " + d.name;
  return (
    '<button type="button" class="dslot dtog" data-dlin="' +
    esc(d.name) +
    '" aria-expanded="' +
    open +
    '" aria-label="' +
    esc(what) +
    '" title="' +
    esc(what) +
    '">' +
    ic(open ? "chev" : "chevr") +
    "</button>"
  );
}
function lineageTd(d, lin, fold, first, goesOn) {
  /* the name cell: chevron and count on an original, tree lines and the step on a made-from dataset */
  var level = lin.depth[d.name] || 0;
  if (level) {
    var open = '<td class="dkid"' + treeStyle(level, goesOn, first) + ">";
    if (!first) return open;
    var shown = shortName(d.name, lin.parent[d.name]),
      step = unsaid(stepLabel(d), shown);
    return (
      open +
      '<span class="delbow"></span>' +
      nameHtml(d.name, shown) +
      (step ? ' <span class="dstep">' + step + "</span>" : "")
    );
  }
  if (!first) return "<td>";
  var count = fold ? madeFromCount(d.name, lin) : 0,
    joint = goesOn && goesOn.kids ? ' style="background:' + treeLine(TREE_FIRST, "low") + '"' : "";
  return (
    "<td" +
    joint +
    ">" +
    chevronSlot(d, lin, fold) +
    nameHtml(d.name, d.name) +
    (count ? ' <span class="dstep">' + count + " made from it</span>" : "")
  );
}
document.addEventListener("click", function (e) {
  var b = e.target.closest && e.target.closest("[data-dlin]");
  if (!b) return;
  e.stopPropagation();
  var name = b.getAttribute("data-dlin");
  DATA_OPEN[name] = !DATA_OPEN[name];
  renderData();
});
