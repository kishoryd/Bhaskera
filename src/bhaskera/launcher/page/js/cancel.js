/* ---- cancel a job, close a chat server ---- */
function doCancel(id, label, btn) {
  var now = Date.now();
  var held = btn && btn.getAttribute("data-sure") === "1";
  if (btn) btn.removeAttribute("data-sure");
  if (!held && !(armed.id === String(id) && now < armed.until)) {
    // without a hold, the first click only arms the button
    armed = { id: String(id), until: now + 5000 };
    if (btn) {
      btn.classList.add("confirm");
      btn.textContent = confirmText(label);
    }
    setTimeout(function () {
      if (armed.id === String(id) && Date.now() >= armed.until) {
        armed = { id: null, until: 0 };
        refresh();
      }
    }, 5200);
    return;
  }
  armed = { id: null, until: 0 };
  if (btn) {
    btn.disabled = true;
    btn.innerHTML =
      '<span class="bspin" aria-hidden="true"></span>' + (/endpoint/i.test(label) ? "Stopping…" : "Cancelling…");
  }
  api("api/launch", {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Requested-With": "bhaskera" },
    body: JSON.stringify({ action: "start", kind: "cancel", job: String(id) }),
  })
    .then(function (r) {
      if (r.j.error) {
        toast(r.j.error);
        if (btn) {
          btn.disabled = false;
          btn.textContent = label;
        }
        return;
      }
      if (r.j.ok) STOPPING[String(id)] = Date.now();
      else if (btn) {
        btn.disabled = false;
        btn.textContent = label;
      }
      toast(
        r.j.ok
          ? "Job #" + id + " is stopping. The cluster can take a minute to end it."
          : "Could not cancel job #" + id + ": " + r.j.output,
      );
      refresh();
    })
    .catch(function () {
      toast("The page could not reach the hub.");
      if (btn) {
        btn.disabled = false;
        btn.textContent = label;
      }
    });
}
document.addEventListener("click", function (e) {
  var b = e.target.closest("[data-cancel]");
  if (b) doCancel(b.getAttribute("data-cancel"), b.getAttribute("data-label") || "Cancel job", b);
});
$("#chat-hide").addEventListener("click", function () {
  chat.open = false;
  renderChat();
});
$("#chat-close").addEventListener("click", function () {
  if (chat.job) doCancel(chat.job, "Stop endpoint", $("#chat-close"));
});
