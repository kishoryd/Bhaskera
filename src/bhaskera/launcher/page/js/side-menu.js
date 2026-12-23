/* The side menu as icons only: by the button at the top left (kept in this browser), and by itself while a details panel is open. */
(function () {
  var k = "exaai.rail",
    on = false,
    saved = null;
  try {
    saved = localStorage.getItem(k);
  } catch (e) {}
  var SMALL = 1440; /* below this width the menu starts as icons only, unless the person chose with the button */
  on = saved === null ? window.innerWidth < SMALL : saved === "1";
  function set(v) {
    on = v;
    document.body.classList.toggle("rail", v);
    var b = $("#railbtn");
    if (b) {
      b.setAttribute("aria-pressed", v);
      b.setAttribute("aria-label", v ? "Show the full menu" : "Show icons only in the menu");
      b.title = v ? "Full menu" : "Icons only";
    }
    if (saved === null && !set.byHand) return;
    try {
      localStorage.setItem(k, v ? "1" : "0");
    } catch (e) {}
  }
  set(on);
  document.addEventListener("click", function (e) {
    if (e.target.closest && e.target.closest("#railbtn")) {
      set.byHand = true;
      saved = on ? "0" : "1";
      set(!on);
    }
  });
  window.addEventListener("resize", function () {
    if (saved === null && window.innerWidth < SMALL !== on) set(window.innerWidth < SMALL);
  });
  $("#sidenav").addEventListener("pointerover", function (e) {
    var b = e.target.closest(".ni"),
      l = b && b.querySelector(".nl");
    if (!l) return;
    if ($("#sidenav").offsetWidth < 100) b.title = l.textContent;
    else if (b.title === l.textContent) b.removeAttribute("title");
  });
})();
function panelLogTimer() {
  metricsTimer();
  if (JS.ptab === "Logs" && JS.sel != null) {
    if (JS.logFor !== JS.sel) {
      stopPanelLog();
      JS.logFor = JS.sel;
    }
    loadPanelLog();
    clearInterval(JS.logTimer);
    JS.logTimer = setInterval(loadPanelLog, 5000);
  } else stopPanelLog();
}
function switchPanelTab(t) {
  var r = jrow(JS.sel);
  if (!r) return;
  JS.ptab = t;
  document.querySelectorAll("#panel .ptabs button").forEach(function (b) {
    var on = b.getAttribute("data-p") === t;
    b.classList.toggle("on", on);
    b.setAttribute("aria-selected", on);
  });
  cink($("#panel .ptabs"));
  var pb = $("#panel .pbody");
  pb.innerHTML = jbody(r);
  pb.scrollTop = 0;
  panelLogTimer();
}
