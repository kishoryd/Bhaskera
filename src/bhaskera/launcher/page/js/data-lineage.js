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
  return { hits: shown, lin: lin, fold: fold };
}
function lineageButton(d, lin, fold) {
  /* "N made from it" on an original, in the plain list only */
  var count = madeFromCount(d.name, lin),
    open = DATA_OPEN[d.name];
  if (!fold || !count || (lin.depth[d.name] || 0) > 0) return "";
  return (
    '<button type="button" class="btn small ghost dlin" data-dlin="' +
    esc(d.name) +
    '" aria-expanded="' +
    (open ? "true" : "false") +
    '">' +
    (open ? "Hide" : count) +
    " made from it</button>"
  );
}
function lineageTd(d, lin, fold, first) {
  /* the name cell; a made-from dataset gets one vertical guide line per level (css .dkid) */
  var level = lin.depth[d.name] || 0;
  var open = level ? '<td class="dkid" style="--lv:' + level + '">' : "<td>";
  if (!first) return open;
  return open + "<b>" + esc(d.name) + "</b>" + lineageButton(d, lin, fold);
}
document.addEventListener("click", function (e) {
  var b = e.target.closest && e.target.closest("[data-dlin]");
  if (!b) return;
  e.stopPropagation();
  var name = b.getAttribute("data-dlin");
  DATA_OPEN[name] = !DATA_OPEN[name];
  renderData();
});
