function gpuRow(o) {
  var ts = o.gpu_types || [];
  if (ts.length < 2) return "";
  var cur = launchForm.gpu || o.default_gpu || "";
  return (
    '<div class="srow"><label class="lbl" for="f-gpu">GPU</label><select id="f-gpu" style="min-width:260px;max-width:480px">' +
    ts
      .map(function (t) {
        return (
          '<option value="' +
          esc(t.name) +
          '"' +
          (t.name === cur ? " selected" : "") +
          ">" +
          esc(t.label) +
          (t.gpus_per_node ? " · " + t.gpus_per_node + " per node" : "") +
          (t.gpu_mem_gb ? " · " + t.gpu_mem_gb + " GB" : "") +
          (t.cpu_arch && t.cpu_arch !== "x86_64" ? " · " + esc(t.cpu_arch) : "") +
          "</option>"
        );
      })
      .join("") +
    '</select><div class="sub">The kind of GPU the job runs on. Each kind has its own partitions, GPUs per node and memory; the partition list shows only the ones with this GPU.</div></div>'
  );
}
function placementRows(o) {
  var parts = [],
    seen = {},
    typed = !!gpuType();
  gpuParts().forEach(function (r) {
    if (!seen[r.partition]) {
      seen[r.partition] = 1;
      parts.push(r.partition);
    }
  });
  if (!typed)
    ((NP.d && NP.d.partitions) || []).forEach(function (r) {
      if (!seen[r.partition]) {
        seen[r.partition] = 1;
        parts.push(r.partition);
      }
    });
  if (launchForm.part && !seen[launchForm.part]) parts.push(launchForm.part);
  return (
    gpuRow(o) +
    '<div class="srow"><label class="lbl" for="f-part">Partition</label><div class="chips"><select id="f-part" style="flex:1;min-width:260px;max-width:480px"><option value="">Automatic, from the node count</option>' +
    parts
      .map(function (p) {
        return "<option" + (launchForm.part === p ? " selected" : "") + ">" + esc(p) + "</option>";
      })
      .join("") +
    "</select>" +
    '<button class="btn small" id="f-seenodes" type="button" aria-pressed="' +
    (NP.open ? "true" : "false") +
    '">' +
    (NP.open ? "Hide nodes" : "See nodes") +
    "</button></div>" +
    '<div class="sub">Automatic sends the job to the partition made for its size. Pick one to choose yourself; the page refuses a node count the partition does not take.</div></div>' +
    '<div class="srow"><label class="lbl" for="f-nodelist">Run on these nodes</label><input id="f-nodelist" type="text" value="' +
    esc(launchForm.nodelist || "") +
    '" placeholder="Any free nodes. Or names, for example gpu001,gpu002 or gpu[001-004]" autocomplete="off">' +
    '<div class="sub">Leave empty and Slurm picks free nodes. Named nodes must belong to the partition; when you name fewer than the node count, Slurm adds the rest. Pick them from See nodes.</div></div>' +
    reservationRow()
  );
}
function reservationRow() {
  if (launchForm.resv === undefined) launchForm.resv = localStorage.getItem("exaai.reservation") || "";
  return (
    '<div class="srow"><label class="lbl" for="f-resv">Reservation</label><input id="f-resv" type="text" value="' +
    esc(launchForm.resv || "") +
    '" placeholder="None. Or the name your administrator gave you" autocomplete="off" spellcheck="false">' +
    '<div class="sub">When an administrator has reserved nodes for you, type the reservation name. The job then runs on those nodes only. The page remembers it for your next jobs.</div></div>'
  );
}
var NP = { open: false, d: null, busy: false, exp: {} };
var PLACED = { train: 1, serve: 1, eval: 1 };
function jobNodes() {
  var k = launchForm.kind;
  return k === "train"
    ? parseInt(val("f-nodes"), 10) || launchForm.nodes || 1
    : k === "serve"
      ? parseInt((launchForm.sv || {}).nodes, 10) || 1
      : k === "eval"
        ? parseInt((launchForm.evx || {}).nd, 10) || 1
        : 1;
}
function setJobNodes(n) {
  var k = launchForm.kind;
  if (k === "train") launchForm.nodes = n;
  else if (k === "serve") {
    launchForm.sv = launchForm.sv || {};
    launchForm.sv.nodes = String(n);
  } else if (k === "eval") {
    launchForm.evx = launchForm.evx || {};
    launchForm.evx.nd = String(n);
  }
}
function nodeNames() {
  return (launchForm.nodelist || "")
    .split(",")
    .map(function (x) {
      return x.trim();
    })
    .filter(Boolean);
}
function npLoad() {
  if (NP.busy) return;
  NP.busy = true;
  drawNodePane();
  fetch("api/gpus", { headers: { "X-Requested-With": "bhaskera" } })
    .then(function (r) {
      return r.json();
    })
    .then(function (d) {
      NP.d = d;
    })
    .catch(function () {
      NP.d = { partitions: [], error: "The page could not reach the hub." };
    })
    .then(function () {
      NP.busy = false;
      drawNodePane();
    });
}
function drawNodePane() {
  var el = $("#nodepane"),
    box = $("#startbox");
  if (!el) return;
  var show = NP.open && !!PLACED[launchForm.kind];
  el.hidden = !show;
  box.classList.toggle("withnodes", show);
  if (!show) return;
  var top = el.scrollTop,
    d = NP.d,
    picked = nodeNames(),
    n = jobNodes();
  var h =
    '<div class="nphd"><b>Nodes on the cluster</b><button class="btn small" type="button" data-np="refresh">' +
    (NP.busy ? "Refreshing …" : "Refresh") +
    '</button><button class="btn small" type="button" data-np="close">Close</button></div>';
  if (!d) {
    el.innerHTML = h + '<p class="muted">Asking Slurm …</p>';
    return;
  }
  var rows = (d.partitions || []).slice();
  if (!rows.length) {
    el.innerHTML = h + '<p class="muted">' + esc(d.error || "No GPU partition found.") + "</p>";
    return;
  }
  var auto = planFor(n),
    cur = launchForm.part || (auto && auto.partition) || rows[0].partition;
  var act =
      rows.filter(function (r) {
        return r.partition === cur;
      })[0] || rows[0],
    others = rows.filter(function (r) {
      return r !== act;
    });
  var size = function (r) {
    return r.min_nodes
      ? r.min_nodes === r.max_nodes
        ? r.min_nodes + " node"
        : r.min_nodes + "–" + r.max_nodes + " nodes"
      : "";
  };
  var fits = function (r) {
    return !r.min_nodes || (n >= r.min_nodes && n <= r.max_nodes);
  };
  var nn = act.node_names || {},
    free = nn.free || [],
    gone = (nn.busy || []).length + (nn.reserved || []).length + (nn.down || []).length;
  var xo = function (k, dflt) {
    return (k in NP.exp ? NP.exp[k] : dflt) ? " open" : "";
  };
  h +=
    '<div class="npact"><div class="npt"><span class="mono">' +
    esc(act.partition) +
    '</span><span class="npstat">' +
    (launchForm.part ? "chosen" : "used for " + n + (n === 1 ? " node" : " nodes")) +
    "</span></div>" +
    '<div class="muted">' +
    act.free_gpus +
    " of " +
    act.gpus +
    " GPUs free" +
    (size(act) ? " · takes " + size(act) : "") +
    (act.up ? "" : " · down") +
    "</div>" +
    (free.length
      ? '<details data-npx="free"' +
        xo("free", true) +
        '><summary>Free nodes <span class="n">' +
        free.length +
        "</span>" +
        (picked.length ? " · " + picked.length + " picked" : "") +
        '</summary><div class="npn">' +
        free
          .map(function (x) {
            return (
              '<button type="button" data-np-node="' +
              esc(x) +
              '" aria-pressed="' +
              (picked.indexOf(x) >= 0) +
              '">' +
              esc(x) +
              "</button>"
            );
          })
          .join("") +
        "</div></details>"
      : '<p class="muted">No free node right now. The job waits in the queue until nodes free up.</p>') +
    (gone
      ? '<details data-npx="gone"' +
        xo("gone", false) +
        '><summary>Not available <span class="n">' +
        gone +
        "</span></summary>" +
        [
          ["Busy", nn.busy],
          ["Reserved", nn.reserved],
          ["Down", nn.down],
        ]
          .filter(function (g) {
            return g[1] && g[1].length;
          })
          .map(function (g) {
            return (
              '<div class="npg">' +
              g[0] +
              " " +
              g[1].length +
              '</div><div class="npn">' +
              g[1]
                .map(function (x) {
                  return "<span>" + esc(x) + "</span>";
                })
                .join("") +
              "</div>"
            );
          })
          .join("") +
        "</details>"
      : "") +
    "</div>";
  if (others.length)
    h +=
      '<div class="npoth"><div class="npg">Other partitions</div>' +
      others
        .map(function (r) {
          return (
            '<div class="npr' +
            (fits(r) ? "" : " nofit") +
            '"><div><span class="mono">' +
            esc(r.partition) +
            '</span><div class="muted">' +
            r.free_gpus +
            " of " +
            r.gpus +
            " GPUs free" +
            (size(r) ? " · " + size(r) : "") +
            '</div></div><button class="btn small" type="button" data-np-part="' +
            esc(r.partition) +
            '">Use</button></div>'
          );
        })
        .join("") +
      "</div>";
  el.innerHTML = h;
  el.scrollTop = top;
}
document.addEventListener(
  "toggle",
  function (e) {
    var k = e.target.getAttribute && e.target.getAttribute("data-npx");
    if (k) NP.exp[k] = e.target.open;
  },
  true,
);
document.addEventListener("click", function (e) {
  var b = e.target.closest && e.target.closest("#f-seenodes,[data-np],[data-np-part],[data-np-node]");
  if (!b) return;
  if (b.id === "f-seenodes") {
    NP.open = !NP.open;
    if (NP.open && !NP.d) npLoad();
    renderStart();
    return;
  }
  if (b.hasAttribute("data-np")) {
    if (b.getAttribute("data-np") === "close") {
      NP.open = false;
      renderStart();
    } else npLoad();
    return;
  }
  if (b.hasAttribute("data-np-part")) {
    var pp = b.getAttribute("data-np-part"),
      r = ((NP.d && NP.d.partitions) || []).filter(function (x) {
        return x.partition === pp;
      })[0],
      n = jobNodes();
    launchForm.part = pp;
    launchForm.nodelist = "";
    NP.exp.free = true;
    setJobNodes(
      r && r.min_nodes && (n < r.min_nodes || n > r.max_nodes) ? (n < r.min_nodes ? r.min_nodes : r.max_nodes) : n,
    );
    renderStart();
    return;
  }
  var x = b.getAttribute("data-np-node"),
    l = nodeNames(),
    at = l.indexOf(x),
    cur = jobNodes();
  if (at >= 0) l.splice(at, 1);
  else l.push(x);
  launchForm.nodelist = l.join(",");
  var inp = $("#f-nodelist");
  if (inp) inp.value = launchForm.nodelist;
  if (!launchForm.part) {
    var ap = planFor(cur);
    if (ap) {
      launchForm.part = ap.partition;
      var sel = $("#f-part");
      if (sel) sel.value = ap.partition;
    }
  }
  if (l.length > cur) {
    setJobNodes(l.length);
    renderStart();
    return;
  }
  showSum();
  drawNodePane();
});
