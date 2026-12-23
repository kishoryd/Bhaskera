/* ---- log window ---- */
document.addEventListener("click", function (e) {
  if (!e.target.closest("#copypath")) return;
  var t = $("#logfile").textContent.split("  (errors:")[0];
  (navigator.clipboard ? navigator.clipboard.writeText(t) : Promise.reject())
    .then(function () {
      e.target.textContent = "Copied";
      setTimeout(function () {
        e.target.textContent = "Copy path";
      }, 1500);
    })
    .catch(function () {
      var r = document.createRange();
      r.selectNodeContents($("#logfile"));
      var sel = getSelection();
      sel.removeAllRanges();
      sel.addRange(r);
    });
});
function loadLog() {
  if (!logJob) return;
  fetch("api/log?job=" + encodeURIComponent(logJob) + "&lines=400", { cache: "no-store" })
    .then(function (r) {
      return r.json();
    })
    .then(function (d) {
      var box = $("#logtext");
      if (d.error) {
        box.textContent = d.error;
        return;
      }
      box.textContent = d.lines.join("\n");
      $("#logmeta").textContent = d.lines.length + " lines, newest at the bottom";
      if (d.path) {
        $("#logfile").textContent =
          d.path + (d.err_path && d.err_path !== d.path ? "  (errors: " + d.err_path + ")" : "");
        $("#logpath").hidden = false;
      } else $("#logpath").hidden = true;
      if ($("#follow").checked) box.scrollTop = box.scrollHeight;
    })
    .catch(function () {
      $("#logmeta").textContent = "could not load the log";
    });
}
document.addEventListener("click", function (e) {
  /* "Open the chat" of an endpoint: the chat of that endpoint, on the Serve page */
  var c = e.target.closest("[data-chat]");
  if (!c) return;
  e.preventDefault();
  chat.job = c.getAttribute("data-chat");
  chat.open = true;
  renderChat();
  go("serve", "#chat-live");
});
document.addEventListener("click", function (e) {
  var b = e.target.closest("[data-log]");
  if (!b) return;
  logJob = b.getAttribute("data-log");
  $("#logtitle").textContent = "Log of " + b.getAttribute("data-name") + " (#" + logJob + ")";
  $("#logtext").textContent = "loading…";
  $("#logbox").showModal();
  loadLog();
  clearInterval(logTimer);
  logTimer = setInterval(loadLog, 5000);
});
function closeLog() {
  clearInterval(logTimer);
  logJob = null;
  if ($("#logbox").open) $("#logbox").close();
}
$("#closelog").addEventListener("click", closeLog);
$("#logbox").addEventListener("close", function () {
  clearInterval(logTimer);
  logJob = null;
});
$("#copylog").addEventListener("click", function () {
  var t = $("#logtext").textContent,
    b = this;
  (navigator.clipboard ? navigator.clipboard.writeText(t) : Promise.reject())
    .then(function () {
      b.textContent = "Copied";
      setTimeout(function () {
        b.textContent = "Copy";
      }, 1500);
    })
    .catch(function () {});
});
