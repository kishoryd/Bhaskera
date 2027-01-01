/* ---- Chart helpers shared by Monitoring and API access (plain SVG) ---- */
var MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
function vDay(d) {
  return MON[d.getMonth()] + " " + d.getDate();
}
function vNice(m) {
  if (m <= 4) return Math.max(1, Math.ceil(m));
  var p = Math.pow(10, Math.floor(Math.log10(m))),
    f = m / p;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * p;
}
function vTip(card, html, x, y) {
  var t = card.querySelector(".vtip");
  if (!html) {
    if (t) t.remove();
    return;
  }
  if (!t) {
    t = document.createElement("div");
    t.className = "vtip";
    card.appendChild(t);
  }
  t.innerHTML = html;
  var cw = card.clientWidth,
    tw = t.offsetWidth;
  t.style.left = Math.max(8, Math.min(cw - tw - 8, x - tw / 2)) + "px";
  t.style.top = Math.max(8, y - t.offsetHeight - 12) + "px";
}
function vBarPath(x, y, w, h) {
  var r = Math.min(4, w / 2, h);
  return (
    "M" +
    x +
    "," +
    (y + h) +
    "V" +
    (y + r) +
    "Q" +
    x +
    "," +
    y +
    " " +
    (x + r) +
    "," +
    y +
    "H" +
    (x + w - r) +
    "Q" +
    (x + w) +
    "," +
    y +
    " " +
    (x + w) +
    "," +
    (y + r) +
    "V" +
    (y + h) +
    "Z"
  );
}
function vH(el) {
  var h = el.clientHeight - 24;
  return h >= 100 ? Math.min(h, 520) : 180;
}
function modelOf(j) {
  return String((j.serve && j.serve.model) || jobLabel(j))
    .split("/")
    .filter(Boolean)
    .pop();
}
