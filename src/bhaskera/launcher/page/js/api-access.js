/* ---- API access: people, their keys and limits, the shared models and the gateway (api/share) ---- */
var AC = null,
  ACF = { q: "", tab: "app" },
  ACARM = { k: "", until: 0 },
  ACD = null,
  ACBUSY = false;
function acApi(form) {
  return api(
    "api/share",
    form
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Requested-With": "bhaskera" },
          body: JSON.stringify(form),
        }
      : { cache: "no-store" },
  );
}
function acLoad() {
  return acApi()
    .then(function (r) {
      if (r.ok) {
        AC = r.j;
        renderAccess();
      }
    })
    .catch(function () {});
}
function acShown() {
  return routeName() === "access";
}
setInterval(function () {
  if (acShown() && !document.hidden) acLoad();
}, 8000);
window.addEventListener("xroute", function () {
  if (acShown()) acLoad();
});
function acDate(t) {
  var d = new Date(t * 1000);
  return vDay(d) + (d.getFullYear() !== new Date().getFullYear() ? ", " + d.getFullYear() : "");
}
function acTokens(u) {
  return (u.in || 0) + (u.out || 0);
}
function acPerson(n) {
  return ((AC && AC.people) || []).filter(function (p) {
    return p.name === n;
  })[0];
}
function acSt(ok, label) {
  return '<span class="st">' + stIcon(ok) + esc(label) + "</span>";
}
function acLive(p) {
  return p.keys.filter(function (k) {
    return !k.state;
  });
}
function acDaysLeft(k) {
  return k.expires ? Math.ceil((k.expires - Date.now() / 1000) / 86400) : null;
}
function acArm(k, label, attrs, cls) {
  var on = ACARM.k === k && Date.now() < ACARM.until;
  return (
    '<button type="button" class="' +
    cls +
    (on ? " confirm" : "") +
    '" data-acarm="' +
    esc(k) +
    '" ' +
    attrs +
    ">" +
    (on ? confirmText(label) : label) +
    "</button>"
  );
}
function acBase() {
  var g = AC && AC.gateway;
  return g
    ? (g.tls ? "https" : "http") + "://" + (g.private ? "localhost:8443" : g.node + ":" + g.port) + "/v1"
    : "http://127.0.0.1:8443/v1";
}
function renderAccess() {
  if (!AC || !acShown()) return;
  var g = AC.gateway,
    today = AC.days.length ? AC.days[AC.days.length - 1] : { requests: 0, in: 0, out: 0, errors: 0 },
    people = AC.people;
  var gb = $("#ac-gwb"),
    arm = !!g && !ACBUSY && ACARM.k === "gw" && Date.now() < ACARM.until;
  $("#acbar").hidden = false;
  $("#acbar").classList.toggle("off", !g);
  $("#ac-gwi").innerHTML = stIcon(g ? "running" : "cancelled");
  $("#ac-gw").textContent = g ? "Gateway is running" : "Gateway is stopped";
  $("#ac-gw-s").textContent = !g
    ? "API keys do not work until you start it."
    : (g.private ? "Only programs on " + g.node + " can connect, at " : "Other machines can connect, at ") +
      acBase() +
      (g.here || g.stops ? "" : ". Stop it from " + g.node + ".");
  gb.hidden = !!g && !g.here && !g.stops;
  gb.disabled = ACBUSY;
  gb.className = (g ? "btn" : "xbtn") + (arm ? " confirm" : "");
  gb.title = g ? "Answers in progress get 15 seconds to finish" : "";
  gb.textContent = ACBUSY ? "Working …" : !g ? "Start gateway" : arm ? "Confirm stop" : "Stop gateway";
  var servers = AC.models.reduce(function (a, m) {
    return a + m.servers.length;
  }, 0);
  $("#ac-m").textContent = AC.models.length;
  $("#ac-m-s").textContent = servers ? servers + (servers === 1 ? " chat server" : " chat servers") : "None running";
  $("#ac-r").textContent = big(today.requests);
  $("#ac-r-s").textContent = today.errors
    ? today.errors + " failed"
    : today.requests
      ? "None failed"
      : "No requests yet";
  $("#ac-t").textContent = big(acTokens(today));
  $("#ac-t-s").textContent = big(today.in) + " question, " + big(today.out) + " answer";
  /* people */
  $("#aptb").hidden = people.length < 2;
  var q = ACF.q.toLowerCase();
  var list = people.filter(function (p) {
    return (
      !q ||
      (
        p.name +
        " " +
        p.keys
          .map(function (k) {
            return k.label + " " + k.id + " " + k.hint;
          })
          .join(" ")
      )
        .toLowerCase()
        .indexOf(q) >= 0
    );
  });
  if (!people.length)
    (($("#aprows").innerHTML =
      '<tr class="nohit"><td colspan="7" class="xempty"><b>Nobody has access yet</b>Use Add person to give someone an API key. The models are private until then.</td></tr>'),
      ($("#pg-ap").innerHTML = ""));
  else if (!list.length)
    (($("#aprows").innerHTML =
      '<tr class="nohit"><td colspan="7" class="muted" style="text-align:center;padding:22px">Nothing matches the filter.</td></tr>'),
      ($("#pg-ap").innerHTML = ""));
  else
    $("#aprows").innerHTML = pageOf("ap", list)
      .map(function (p) {
        var live = acLive(p),
          soon = live
            .map(acDaysLeft)
            .filter(function (d) {
              return d != null && d <= 14;
            })
            .sort(function (a, b) {
              return a - b;
            })[0];
        return (
          '<tr data-side="person|' +
          esc(p.name) +
          '"><td><b style="font-weight:500">' +
          esc(p.name) +
          "</b></td><td>" +
          (!p.enabled ? acSt("cancelled", "Off") : live.length ? acSt("running", "On") : acSt("failed", "No key")) +
          "</td><td>" +
          live.length +
          (soon != null
            ? '<span class="sb">one expires in ' + soon + (soon === 1 ? " day" : " days") + "</span>"
            : "") +
          '</td><td class="muted" title="' +
          esc(p.models.join(", ")) +
          '">' +
          esc(p.models.join(", ") || "All") +
          '</td><td class="num">' +
          big(p.today.requests || 0) +
          '</td><td class="num">' +
          big(p.today.tokens || 0) +
          (p.limits.tokens_per_day ? '<span class="sb">of ' + big(p.limits.tokens_per_day) + "</span>" : "") +
          '</td><td class="dact">' +
          rowActs([riaBtn("eye", "Open details", 'data-ropen="1"')], "", []) +
          "</td></tr>"
        );
      })
      .join("");
  /* shared models */
  $("#asrows").innerHTML = AC.models.length
    ? AC.models
        .map(function (m) {
          return m.servers
            .map(function (s, i) {
              var st =
                s.up === true
                  ? acSt("running", "Ready")
                  : s.up === false
                    ? acSt("failed", "Not answering")
                    : acSt("queued", g ? "Checking" : "Gateway off");
              return (
                "<tr" +
                (/^\d+$/.test(s.job) ? ' data-acjob="' + esc(s.job) + '"' : "") +
                "><td>" +
                (i
                  ? '<span class="muted">' + esc(m.name) + "</span>"
                  : '<b style="font-weight:500">' + esc(m.name) + "</b>") +
                "</td><td>" +
                st +
                "</td><td>" +
                esc(s.model || "–") +
                '<span class="sb">' +
                esc(
                  [s.adapter, ENGINES[s.engine] || s.engine, s.context ? big(s.context) + " tokens of context" : ""]
                    .filter(Boolean)
                    .join(" · "),
                ) +
                '</span></td><td class="num">' +
                (s.active || 0) +
                '</td><td class="muted">' +
                (s.ends ? acEnds(s.ends) : "–") +
                "</td>" +
                (/^\d+$/.test(s.job) ? jidCell(s.job) : '<td class="muted">' + esc(s.node) + "</td>") +
                "</tr>"
              );
            })
            .join("");
        })
        .join("")
    : '<tr class="nohit"><td colspan="6" class="xempty"><b>No model is shared</b>Use Share a model to start one under a name. Start it twice to serve more people.</td></tr>';
  var mixed = AC.models.filter(function (m) {
      return m.mixed;
    }),
    w = $("#acwarn");
  if (w) w.remove();
  if (mixed.length)
    document.querySelector(".view[data-view=access] .ackpi").insertAdjacentHTML(
      "afterend",
      '<div class="acwarn" id="acwarn" role="alert">' +
        esc(
          mixed
            .map(function (m) {
              return m.name;
            })
            .join(", "),
        ) +
        " is answered by different models. Stop one of them, or give it another name.</div>",
    );
  /* changes */
  $("#acchg").hidden = !AC.changes.length;
  $("#agrows").innerHTML = pageOf("ag", AC.changes)
    .map(function (c) {
      return (
        '<tr><td class="muted" title="' +
        esc(new Date(c.t * 1000).toLocaleString()) +
        '">' +
        ago(c.t) +
        "</td><td>" +
        esc(c.by) +
        "</td><td>" +
        esc(c.action.charAt(0).toUpperCase() + c.action.slice(1)) +
        '</td><td class="muted" title="' +
        esc(acChange(c)) +
        '">' +
        esc(acChange(c)) +
        "</td></tr>"
      );
    })
    .join("");
  acConnect();
  drawUse();
  if (RS && RS.key.indexOf("person|") === 0 && !RS.editing) {
    var n = RS.key.slice(7);
    if (acPerson(n)) personDetails(n, true);
    else sideClose();
  } else sideMark();
}
function acEnds(t) {
  var s = t - Date.now() / 1000;
  return s <= 0
    ? "now"
    : s < 5400
      ? "in " + Math.max(1, Math.round(s / 60)) + " min"
      : s < 172800
        ? "in " + Math.round(s / 3600) + " h"
        : acDate(t);
}
var ACW = {
  user: "",
  key: "",
  new_key: "new key",
  expires: "expires",
  label: "label",
  models: "models",
  networks: "from",
  rpm: "requests a minute",
  tpm: "tokens a minute",
  tokens_per_day: "tokens a day",
  concurrent: "at the same time",
  grace_hours: "hours of overlap",
  enabled: "",
};
function acChange(c) {
  return Object.keys(c)
    .filter(function (k) {
      return ["t", "by", "action"].indexOf(k) < 0;
    })
    .map(function (k) {
      var v = c[k];
      if (k === "enabled") return v ? "switched on" : "switched off";
      if (Array.isArray(v)) v = v.join(", ") || "all";
      if (v === 0 && /rpm|tpm|tokens|concurrent/.test(k)) v = "no limit on";
      return /rpm|tpm|tokens|concurrent|grace/.test(k) ? v + " " + ACW[k] : (ACW[k] ? ACW[k] + " " : "") + v;
    })
    .join(" · ");
}
function acConnect() {
  var m = (AC.models[0] || {}).name || "<shared name>",
    b = acBase(),
    g = AC.gateway,
    t = ACF.tab;
  $("#actabs").innerHTML = [
    ["app", "Any app"],
    ["py", "Python"],
    ["curl", "curl"],
  ]
    .map(function (x) {
      return (
        '<button role="tab" data-actab="' +
        x[0] +
        '" aria-selected="' +
        (t === x[0]) +
        '" class="' +
        (t === x[0] ? "on" : "") +
        '">' +
        x[1] +
        "</button>"
      );
    })
    .join("");
  var code =
    t === "py"
      ? 'import os\nfrom openai import OpenAI\n\nclient = OpenAI(base_url="' +
        b +
        '",\n                api_key=os.environ["EXAAI_API_KEY"])\nanswer = client.chat.completions.create(\n    model="' +
        m +
        '",\n    messages=[{"role": "user", "content": "Hello"}])\nprint(answer.choices[0].message.content)'
      : "curl " +
        b +
        '/chat/completions \\\n  -H "Authorization: Bearer $EXAAI_API_KEY" \\\n  -H "Content-Type: application/json" \\\n  -d \'{"model": "' +
        m +
        '", "messages": [{"role": "user", "content": "Hello"}]}\'';
  var h =
    t === "app"
      ? '<dl><dt>Address</dt><dd class="mono">' +
        esc(b) +
        '</dd><dt>API key</dt><dd>The key you gave the person</dd><dt>Model</dt><dd class="mono">' +
        (AC.models
          .map(function (x) {
            return esc(x.name);
          })
          .join("<br>") || esc(m)) +
        "</dd></dl><p>Works with programs that accept an OpenAI address and key.</p>"
      : "<pre>" + esc(code) + '</pre><button type="button" class="btn small accopy" data-accopy="1">Copy</button>';
  if (!g) h += "<p>The gateway is stopped. Start it to use this address.</p>";
  else if (g.private)
    h +=
      '<p>This address works on your laptop while the dashboard tunnel is open. If it does not connect, run <span class="mono">bhaskera-dashboard ray --info</span> for the current tunnel command. On ' +
      esc(g.node) +
      ' itself, use <span class="mono">' +
      (g.tls ? "https" : "http") +
      "://127.0.0.1:" +
      g.port +
      '/v1</span>.</p><p>People with their own account on this cluster run <span class="mono">bhaskera-gateway tunnel --node ' +
      esc(g.node) +
      " --port " +
      g.port +
      "</span> there. It prints the command for their laptop. Opening the gateway to other machines is in the documentation, under Sharing a model.</p>";
  if ($("#acconn")._h !== h) {
    $("#acconn").innerHTML = h;
    $("#acconn")._h = h;
    $("#acconn")._code = code;
  }
}
function drawUse() {
  var el = $("#v-use");
  if (!el || !el.clientWidth || !AC) return;
  var days = AC.days,
    total = days.reduce(function (a, x) {
      return a + acTokens(x);
    }, 0);
  $("#v-use-n").innerHTML = big(total) + "<small>tokens</small>";
  if (!total) {
    el.innerHTML = '<div class="empty">No requests in the last 30 days.</div>';
    el.onmousemove = null;
    return;
  }
  var W = el.clientWidth - 48,
    H = vH(el),
    L = 44,
    B = 22,
    T = 8,
    pw = W - L,
    ph = H - B - T,
    max = vNice(Math.max.apply(null, days.map(acTokens))),
    n = days.length,
    band = pw / n,
    bw = Math.max(2, Math.min(16, band - 2)),
    y = function (v) {
      return T + ph - (ph * v) / max;
    };
  var dt = function (x) {
    var p = x.day.split("-");
    return new Date(+p[0], p[1] - 1, +p[2]);
  };
  el.innerHTML =
    '<svg viewBox="0 0 ' +
    W +
    " " +
    H +
    '" height="' +
    H +
    '" role="img" aria-label="Tokens per day over the last 30 days, ' +
    big(total) +
    ' in all">' +
    [0, max / 2, max]
      .map(function (v) {
        return (
          '<line class="grid" x1="' +
          L +
          '" x2="' +
          W +
          '" y1="' +
          y(v) +
          '" y2="' +
          y(v) +
          '"/><text class="axis" x="' +
          (L - 8) +
          '" y="' +
          (y(v) + 4) +
          '" text-anchor="end">' +
          big(v) +
          "</text>"
        );
      })
      .join("") +
    days
      .map(function (x, i) {
        var v = acTokens(x),
          cx = L + band * i + band / 2;
        return (
          '<g data-i="' +
          i +
          '"><rect class="hit" x="' +
          (L + band * i) +
          '" y="' +
          T +
          '" width="' +
          band +
          '" height="' +
          ph +
          '"/>' +
          (v ? '<path class="bar" d="' + vBarPath(cx - bw / 2, y(v), bw, (ph * v) / max) + '"/>' : "") +
          "</g>"
        );
      })
      .join("") +
    days
      .map(function (x, i) {
        return i % 7 === 2 || i === n - 1
          ? '<text class="axis" x="' +
              (L + band * i + band / 2) +
              '" y="' +
              (H - 4) +
              '" text-anchor="middle">' +
              (i === n - 1 ? "Today" : vDay(dt(x))) +
              "</text>"
          : "";
      })
      .join("") +
    "</svg>" +
    '<table class="vh"><caption>Tokens per day</caption><tr><th>Day</th><th>Requests</th><th>Question tokens</th><th>Answer tokens</th></tr>' +
    days
      .filter(function (x) {
        return x.requests;
      })
      .map(function (x) {
        return (
          "<tr><td>" + vDay(dt(x)) + "</td><td>" + x.requests + "</td><td>" + x.in + "</td><td>" + x.out + "</td></tr>"
        );
      })
      .join("") +
    "</table>";
  el.onmousemove = function (e) {
    var gg = e.target.closest && e.target.closest("g[data-i]"),
      card = el.closest(".vcard");
    el.querySelectorAll("g.on").forEach(function (o) {
      o.classList.remove("on");
    });
    if (!gg) {
      vTip(card, null);
      return;
    }
    gg.classList.add("on");
    var x = days[+gg.getAttribute("data-i")],
      rc = card.getBoundingClientRect(),
      br = gg.getBoundingClientRect();
    vTip(
      card,
      "<b>" +
        vDay(dt(x)) +
        "</b><br>" +
        big(acTokens(x)) +
        " tokens<br><span>" +
        x.requests +
        (x.requests === 1 ? " request" : " requests") +
        " · " +
        big(x.in) +
        " question · " +
        big(x.out) +
        " answer</span>",
      br.left - rc.left + br.width / 2,
      br.top - rc.top + 20,
    );
  };
  el.onmouseleave = function () {
    el.querySelectorAll("g.on").forEach(function (o) {
      o.classList.remove("on");
    });
    vTip(el.closest(".vcard"), null);
  };
}
window.addEventListener("resize", function () {
  if (acShown()) drawUse();
});
/* one person, in the side panel */
function personDetails(n, keep) {
  var p = acPerson(n);
  if (!p) return;
  var L = p.limits,
    lim = function (v, t) {
      return v ? big(v) + " " + t : "No limit";
    },
    now = Date.now() / 1000;
  var keys = p.keys
    .map(function (k) {
      var d = acDaysLeft(k);
      return (
        '<div class="ackeyrow"><div class="h"><b>' +
        esc(k.label) +
        "</b><code>" +
        esc(k.hint) +
        "</code>" +
        (k.state
          ? '<span class="muted">' + (k.state === "revoked" ? "Revoked" : "Expired") + "</span>"
          : '<span class="g">' +
            acArm(
              "rot|" + k.id,
              "Rotate",
              'title="Make a new key. The old one works for ' + AC.defaults.grace_hours + ' more hours."',
              "btn small",
            ) +
            acArm("rev|" + k.id, "Revoke", 'title="The key stops working at once"', "btn small") +
            "</span>") +
        "</div>" +
        '<div class="d">' +
        [
          k.state
            ? ""
            : k.expires
              ? d <= 1 && k.expires - now < 86400
                ? "Expires in " + Math.max(1, Math.round((k.expires - now) / 3600)) + " h"
                : "Expires " + acDate(k.expires)
              : "Never expires",
          "last used " + (k.used ? ago(k.used) : "never"),
          k.models.length ? "only " + k.models.join(", ") : "",
          k.networks.length ? "from " + k.networks.join(", ") : "",
        ]
          .filter(Boolean)
          .map(esc)
          .join(" · ") +
        "</div></div>"
      );
    })
    .join("");
  var h =
    analysisCard("Keys", keys || '<span class="muted">No keys. Use New key to make one.</span>') +
    analysisCard(
      "Limits",
      "<table>" +
        kv("Requests", lim(L.rpm, "a minute")) +
        kv("At the same time", L.concurrent ? String(L.concurrent) : "No limit") +
        kv("Tokens", lim(L.tpm, "a minute")) +
        kv("Tokens a day", L.tokens_per_day ? big(L.tokens_per_day) : "No limit") +
        kv("Models", esc(p.models.join(", ") || "All")) +
        "</table>",
    ) +
    analysisCard(
      "Use",
      '<table><thead><tr><th style="text-align:left"></th><th class="num">Requests</th><th class="num">Question tokens</th><th class="num">Answer tokens</th></tr></thead><tbody>' +
        [
          ["Today", p.today],
          ["Last 30 days", p.month],
        ]
          .map(function (x) {
            return (
              "<tr><td>" +
              x[0] +
              '</td><td class="num">' +
              big(x[1].requests || 0) +
              '</td><td class="num">' +
              big(x[1].in || 0) +
              '</td><td class="num">' +
              big(x[1].out || 0) +
              "</td></tr>"
            );
          })
          .join("") +
        "</tbody></table>",
    );
  var a = 'data-acn="' + esc(n) + '"';
  sideOpen({
    key: "person|" + n,
    sub: "API access" + (p.enabled ? "" : " · switched off"),
    title: n,
    html: h,
    keep: keep,
    actions: [
      xb("", a + ' data-acdo="newkey"', "New key"),
      xb("x2", a + ' data-acdo="edit"', "Edit limits"),
      p.enabled
        ? acArm(
            "off|" + n,
            "Switch off",
            'title="All keys of this person stop working until you switch them on again"',
            "xbtn x2",
          )
        : xb("x2", a + ' data-acdo="on"', "Switch on"),
      acArm("del|" + n, "Remove", 'title="Remove this person and all their keys"', "xbtn danger"),
    ],
  });
}
function acField(id, label, input, sub) {
  return (
    '<div class="srow"><label class="lbl" for="' +
    id +
    '">' +
    label +
    "</label>" +
    input +
    (sub ? '<div class="sub">' + sub + "</div>" : "") +
    "</div>"
  );
}
function acLimitFields(L, models) {
  var n = function (id, k) {
    return '<input id="' + id + '" type="number" min="0" step="1" value="' + (L[k] || "") + '" placeholder="No limit">';
  };
  return (
    '<div class="acnum">' +
    acField("ac-rpm", "Requests a minute", n("ac-rpm", "rpm")) +
    acField("ac-con", "At the same time", n("ac-con", "concurrent")) +
    acField("ac-tpm", "Tokens a minute", n("ac-tpm", "tpm"), "Question and answer together.") +
    acField("ac-tpd", "Tokens a day", n("ac-tpd", "tokens_per_day"), "Starts again at midnight.") +
    "</div>" +
    acField(
      "ac-models",
      "Models",
      '<input id="ac-models" type="text" value="' +
        esc(models.join(", ")) +
        '" placeholder="All shared models" spellcheck="false" autocomplete="off">',
      "Shared names this person may use, with commas between them. Leave empty for all.",
    )
  );
}
function acList(id) {
  return $("#" + id)
    .value.split(",")
    .map(function (x) {
      return x.trim();
    })
    .filter(Boolean);
}
function acLimitData() {
  return {
    rpm: $("#ac-rpm").value || 0,
    concurrent: $("#ac-con").value || 0,
    tpm: $("#ac-tpm").value || 0,
    tokens_per_day: $("#ac-tpd").value || 0,
    models: acList("ac-models"),
  };
}
function personEdit(n) {
  var p = acPerson(n);
  if (!p) return;
  sideOpen({
    key: "person|" + n,
    sub: "Edit limits",
    title: n,
    editing: true,
    html:
      '<div class="pedit">' +
      acLimitFields(p.limits, p.models) +
      '<div id="ac-msg" class="sub" style="color:var(--bad)" role="alert"></div></div>',
    actions: [
      xb("", 'data-acdo="save" data-acn="' + esc(n) + '"', "Save"),
      xb("x2", 'data-acdo="back" data-acn="' + esc(n) + '"', "Cancel"),
    ],
  });
  tipify($("#rpbody"));
}
/* the dialog: a new person, a new key, and the key itself, which is shown once */
function acDays() {
  return (
    '<select id="ac-days">' +
    [
      [30, "30 days"],
      [90, "90 days"],
      [180, "180 days"],
      [365, "1 year"],
      [0, "Never"],
    ]
      .map(function (x) {
        return (
          '<option value="' + x[0] + '"' + (x[0] === AC.defaults.days ? " selected" : "") + ">" + x[1] + "</option>"
        );
      })
      .join("") +
    "</select>"
  );
}
function acOpen(kind, name) {
  ACD = { kind: kind, name: name || "" };
  $("#actitle").textContent = kind === "add" ? "Add person" : "New key for " + name;
  $("#acgo").textContent = kind === "add" ? "Add and create key" : "Create key";
  $("#acgo").hidden = false;
  $("#acgo").disabled = false;
  $("#acclose").textContent = "Close";
  $("#acbody").innerHTML =
    (kind === "add"
      ? acField(
          "ac-name",
          "Name",
          '<input id="ac-name" type="text" maxlength="64" placeholder="asha" spellcheck="false" autocomplete="off">',
          "A person or a program. Letters, digits and . _ @ -",
        )
      : "") +
    '<div class="acnum">' +
    acField(
      "ac-label",
      "Key label",
      '<input id="ac-label" type="text" maxlength="64" value="' +
        (kind === "add" ? "default" : "") +
        '" placeholder="laptop" spellcheck="false" autocomplete="off">',
      "What the key is for. Give every laptop or program its own key, so one can be stopped without the others.",
    ) +
    acField("ac-days", "Expires after", acDays(), "The key stops working then. Rotate it before that.") +
    "</div>" +
    (kind === "add"
      ? '<div class="srow"><details><summary>Limits</summary><div style="margin-top:12px">' +
        acLimitFields(AC.defaults, []) +
        "</div></details></div>"
      : acField(
          "ac-kmodels",
          "Only these models",
          '<input id="ac-kmodels" type="text" placeholder="All this person may use" spellcheck="false" autocomplete="off">',
          "Shared names, with commas between them.",
        ) +
        acField(
          "ac-net",
          "Only from",
          '<input id="ac-net" type="text" placeholder="Anywhere" spellcheck="false" autocomplete="off">',
          "Addresses or networks the key may be used from, such as 10.0.0.0/8. Leave it empty for people who connect through a tunnel: their requests come from this machine.",
        )) +
    '<div id="ac-msg" class="sub" style="color:var(--bad);margin-top:12px" role="alert"></div>';
  tipify($("#acbody"));
  if (!$("#acbox").open) $("#acbox").showModal();
  setTimeout(function () {
    var e = $(kind === "add" ? "#ac-name" : "#ac-label");
    if (e) e.focus();
  }, 60);
}
function acShowKey(name, key, note) {
  ACD = null;
  $("#actitle").textContent = "API key for " + name;
  $("#acgo").hidden = true;
  $("#acclose").textContent = "Done";
  $("#acbody").innerHTML =
    '<p style="margin:0 0 12px">Copy the key now and send it privately. It is not shown again.</p><div class="ackey"><input id="ac-key" type="text" readonly aria-label="API key"><button type="button" class="btn primary" id="ac-keycopy">Copy</button></div><p class="muted" style="margin:16px 0 0;font-size:14px">If it is lost or leaked, revoke it and make a new one.</p>' +
    (note ? '<p class="muted" style="margin:8px 0 0;font-size:14px">' + esc(note) + "</p>" : "");
  $("#ac-key").value = key;
  if (!$("#acbox").open) $("#acbox").showModal();
  $("#ac-key").select();
}
$("#acclose").addEventListener("click", function () {
  $("#acbox").close();
});
$("#acbox").addEventListener("close", function () {
  $("#acbody").innerHTML = "";
  ACD = null;
});
$("#acbox").addEventListener("keydown", function (e) {
  if (e.key === "Enter" && e.target.tagName === "INPUT" && ACD && !$("#acgo").disabled) {
    e.preventDefault();
    $("#acgo").click();
  }
});
$("#acgo").addEventListener("click", function () {
  if (!ACD) return;
  var f = {
    action: ACD.kind === "add" ? "add" : "key",
    name: ACD.kind === "add" ? $("#ac-name").value.trim() : ACD.name,
    label: $("#ac-label").value.trim(),
    days: $("#ac-days").value,
  };
  if (!f.name) {
    $("#ac-msg").textContent = "Give a name.";
    $("#ac-name").focus();
    return;
  }
  if (!f.label) {
    $("#ac-msg").textContent = "Give the key a label.";
    $("#ac-label").focus();
    return;
  }
  if (ACD.kind === "add") Object.assign(f, acLimitData());
  else {
    f.models = acList("ac-kmodels");
    f.networks = acList("ac-net");
  }
  $("#acgo").disabled = true;
  $("#ac-msg").textContent = "";
  acApi(f)
    .then(function (r) {
      if (!r.ok) {
        $("#acgo").disabled = false;
        $("#ac-msg").textContent = r.j.error || "That did not work.";
        return;
      }
      acShowKey(f.name, r.j.key);
      acLoad();
    })
    .catch(function () {
      $("#acgo").disabled = false;
      $("#ac-msg").textContent = "The page could not reach the hub.";
    });
});
function acDo(form, said) {
  return acApi(form)
    .then(function (r) {
      if (!r.ok) toast(r.j.error || "That did not work.");
      else if (r.j.key)
        acShowKey(
          (RS && RS.key.slice(7)) || form.name || "",
          r.j.key,
          form.action === "rotate" ? "The old key works for " + AC.defaults.grace_hours + " more hours." : "",
        );
      else if (said) toast(said, { check: true });
      return acLoad().then(function () {
        return r.ok;
      });
    })
    .catch(function () {
      toast("The page could not reach the hub.");
    });
}
document.addEventListener("input", function (e) {
  if (e.target.id === "apq") {
    ACF.q = e.target.value;
    PG.ap = 0;
    renderAccess();
  }
});
document.addEventListener("click", function (e) {
  var t = e.target,
    b;
  if (!t.closest) return;
  if (t.closest("#ac-add")) {
    if (AC) acOpen("add");
    return;
  }
  if (t.closest("#ac-share")) {
    launchForm.hours = "";
    openStart("serve");
    launchForm.shareOn = true;
    if (launchForm.opts) renderStart();
    return;
  }
  if ((b = t.closest("[data-actab]"))) {
    ACF.tab = b.getAttribute("data-actab");
    acConnect();
    return;
  }
  if ((b = t.closest("[data-accopy]"))) {
    copyText($("#acconn")._code, "Copied.", b);
    return;
  }
  if ((b = t.closest("#ac-keycopy"))) {
    copyText($("#ac-key").value, "Key copied.", b);
    return;
  }
  if ((b = t.closest("#ac-gwb"))) {
    if (ACBUSY || !AC) return;
    var on = !!AC.gateway;
    if (on && !(ACARM.k === "gw" && Date.now() < ACARM.until)) {
      ACARM = { k: "gw", until: Date.now() + 5000 };
      renderAccess();
      setTimeout(renderAccess, 5100);
      return;
    }
    ACBUSY = true;
    ACARM = { k: "", until: 0 };
    renderAccess();
    acDo(
      { action: on ? "stop" : "start" },
      on ? "Gateway stopped." : "Gateway started. It answers only on this machine.",
    ).then(function () {
      ACBUSY = false;
      renderAccess();
    });
    return;
  }
  if ((b = t.closest("[data-acarm]"))) {
    var k = b.getAttribute("data-acarm"),
      p = k.split("|"),
      v = k.slice(p[0].length + 1);
    if (!(ACARM.k === k && Date.now() < ACARM.until)) {
      ACARM = { k: k, until: Date.now() + 5000 };
      renderAccess();
      setTimeout(renderAccess, 5100);
      return;
    }
    ACARM = { k: "", until: 0 };
    if (p[0] === "rot") acDo({ action: "rotate", key: v });
    else if (p[0] === "rev") acDo({ action: "revoke", key: v }, "Key revoked.");
    else if (p[0] === "off") acDo({ action: "off", name: v }, v + " is switched off.");
    else if (p[0] === "del") acDo({ action: "remove", name: v }, v + " was removed.");
    return;
  }
  if ((b = t.closest("[data-acdo]"))) {
    var n = b.getAttribute("data-acn"),
      what = b.getAttribute("data-acdo");
    if (what === "newkey") acOpen("key", n);
    else if (what === "edit") personEdit(n);
    else if (what === "back") {
      RS.editing = false;
      personDetails(n);
    } else if (what === "on") acDo({ action: "on", name: n }, n + " is switched on.");
    else if (what === "save") {
      b.disabled = true;
      acApi(Object.assign({ action: "limits", name: n }, acLimitData()))
        .then(function (r) {
          b.disabled = false;
          if (!r.ok) {
            $("#ac-msg").textContent = r.j.error;
            return;
          }
          RS.editing = false;
          toast("Limits saved.", { check: true });
          acLoad().then(function () {
            personDetails(n);
          });
        })
        .catch(function () {
          b.disabled = false;
          $("#ac-msg").textContent = "The page could not reach the hub.";
        });
    }
    return;
  }
  if ((b = t.closest("#asrows tr[data-acjob]")) && !t.closest("[data-jcp]")) {
    go("home");
    jselect(Number(b.getAttribute("data-acjob")));
  }
});
if (acShown()) acLoad();
