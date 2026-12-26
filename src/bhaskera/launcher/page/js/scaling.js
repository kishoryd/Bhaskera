/* ---- Traffic and copies of each shared model (api/scale), on the Inference and API access pages: the last
   15 minutes per model, one copy more or less, and scaling by itself. ---- */
var SC = null,
  SCBUSY = false,
  SCEDIT = "";
function scApi(form) {
  return api(
    "api/scale",
    form
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Requested-With": "bhaskera" },
          body: JSON.stringify(form),
        }
      : { cache: "no-store" },
  );
}
function scHost() {
  var r = routeName();
  return r === "serve" ? $("#sc-serve") : r === "access" ? $("#sc-access") : null;
}
function scLoad() {
  if (!scHost()) return Promise.resolve();
  return scApi()
    .then(function (r) {
      if (r.ok) {
        SC = r.j;
        renderScaling();
      }
    })
    .catch(function () {});
}
setInterval(function () {
  if (scHost() && !document.hidden && !SCBUSY && !SCEDIT) scLoad();
}, 8000);
window.addEventListener("xroute", function () {
  SCEDIT = "";
  scLoad();
});
function scTime(v) {
  return v == null ? "–" : v < 1 ? Math.round(v * 1000) + " ms" : (v < 10 ? v.toFixed(1) : Math.round(v)) + " s";
}
function scTwo(main, slow) {
  return main == null ? "–" : scTime(main) + '<span class="sb">Slowest 5%: ' + scTime(slow) + "</span>";
}
function scCopies(m) {
  var starting = m.copies - m.ready;
  return m.copies + (starting > 0 ? '<span class="sb">' + starting + " starting</span>" : "");
}
function scRule(m) {
  return m.auto ? "By itself" + '<span class="sb">' + m.min + " to " + m.max + " copies</span>" : "By hand";
}
function scButtons(m) {
  var n = esc(m.name),
    canAdd = m.copies < m.max,
    canDel = m.added.length > 0 && m.copies > m.min;
  return (
    '<td class="scact"><button type="button" class="btn small" data-scadd="' +
    n +
    '"' +
    (canAdd ? "" : ' disabled title="Already the most copies allowed"') +
    '>Add copy</button><button type="button" class="btn small" data-scdel="' +
    n +
    '"' +
    (canDel ? "" : ' disabled title="Only copies added here can be removed, down to the fewest allowed"') +
    '>Remove copy</button><button type="button" class="btn small" data-scset="' +
    n +
    '" aria-expanded="' +
    (SCEDIT === m.name) +
    '">Scaling</button></td>'
  );
}
function scRow(m) {
  var L = m.live || {};
  return (
    '<tr><td><b style="font-weight:500">' +
    esc(m.name) +
    '</b></td><td class="num">' +
    scCopies(m) +
    '</td><td class="num">' +
    (L.users == null ? 0 : L.users) +
    '</td><td class="num">' +
    m.waiting +
    '</td><td class="num">' +
    scTwo(L.first_typical, L.first_slow) +
    '</td><td class="num">' +
    scTwo(L.tpot_typical, L.tpot_slow) +
    "</td><td>" +
    scRule(m) +
    "</td>" +
    scButtons(m) +
    "</tr>" +
    (SCEDIT === m.name ? scEditor(m) : "")
  );
}
function scEditor(m) {
  return (
    '<tr class="scedit"><td colspan="8"><div class="scform">' +
    '<div class="srow"><label class="tgl"><input type="checkbox" role="switch" id="sc-auto"' +
    (m.auto ? " checked" : "") +
    '><span class="tgl-t" aria-hidden="true"></span><span>Scale by itself</span></label>' +
    '<div class="sub">A copy is added when 4 or more requests wait for each copy, or the slowest first words take 10 s, for a minute. ' +
    "A copy added here is stopped after 15 minutes without requests. After a change it waits 10 minutes. " +
    "This needs the gateway running.</div></div>" +
    '<div class="srow"><label class="lbl" for="sc-min">Fewest copies</label><input type="number" id="sc-min" min="1" max="32" value="' +
    m.min +
    '"><div class="sub">Never fewer than this, also when it is quiet.</div></div>' +
    '<div class="srow"><label class="lbl" for="sc-max">Most copies</label><input type="number" id="sc-max" min="1" max="32" value="' +
    m.max +
    '"><div class="sub">Each copy is one more job with the same GPUs as the first, so it uses your allocation.</div></div>' +
    '<div class="scbtns"><button type="button" class="btn primary small" data-scsave="' +
    esc(m.name) +
    '">Save</button><button type="button" class="btn small" data-sccancel>Cancel</button></div>' +
    "</div></td></tr>"
  );
}
function scSection(id) {
  var auto = (SC.models || []).some(function (m) {
    return m.auto;
  });
  return (
    '<div class="dth"><h2 id="' +
    id +
    '-h">Traffic and copies</h2><span>Last 15 minutes. When people wait, add a copy on another node.</span></div>' +
    (auto && !SC.gateway
      ? '<div class="acwarn"><span>Scaling by itself needs the gateway. Start it on the API access page.</span></div>'
      : "") +
    '<div class="tw"><table class="mtab sctab"><colgroup><col /><col style="width:9%" /><col style="width:7%" />' +
    '<col style="width:7%" /><col style="width:12%" /><col style="width:12%" /><col style="width:12%" />' +
    '<col style="width:330px" /></colgroup><thead><tr><th>Name</th><th class="num">Copies</th><th class="num">People</th>' +
    '<th class="num">Waiting</th><th class="num">First word</th><th class="num">Time per token</th><th>Scaling</th>' +
    '<th><span class="vh">Actions</span></th></tr></thead><tbody>' +
    SC.models.map(scRow).join("") +
    "</tbody></table></div>"
  );
}
function renderScaling() {
  var host = scHost();
  if (!host || !SC) return;
  host.hidden = !(SC.models || []).length;
  if (host.hidden) return;
  setHtml(host, scSection(host.id));
  tipify(host);
}
function scSend(form, busyText) {
  SCBUSY = true;
  toast(busyText, { busy: true, sticky: true });
  return scApi(form)
    .then(function (r) {
      toast(r.ok ? r.j.text || "Saved." : r.j.error || "That did not work.", r.ok ? { check: true } : {});
      if (r.ok) SCEDIT = "";
    })
    .catch(function () {
      toast("The page could not reach its server.");
    })
    .then(function () {
      SCBUSY = false;
      return scLoad();
    });
}
function scSave(name) {
  scSend(
    { name: name, action: "settings", auto: $("#sc-auto").checked, min: $("#sc-min").value, max: $("#sc-max").value },
    "Saving the scaling of " + name + "…",
  );
}
document.addEventListener("click", function (e) {
  var b = e.target.closest
    ? e.target.closest("[data-scadd],[data-scdel],[data-scset],[data-scsave],[data-sccancel]")
    : null;
  if (!b || SCBUSY || b.disabled) return;
  if (b.hasAttribute("data-scadd")) {
    var a = b.getAttribute("data-scadd");
    scSend({ name: a, action: "add" }, "Starting a copy of " + a + "…");
  } else if (b.hasAttribute("data-scdel")) {
    var d = b.getAttribute("data-scdel");
    scSend({ name: d, action: "remove" }, "Stopping a copy of " + d + "…");
  } else if (b.hasAttribute("data-scset")) {
    var n = b.getAttribute("data-scset");
    SCEDIT = SCEDIT === n ? "" : n;
    renderScaling();
  } else if (b.hasAttribute("data-scsave")) {
    scSave(b.getAttribute("data-scsave"));
  } else {
    SCEDIT = "";
    renderScaling();
  }
});
