/* ---- data jobs (clean, split, tokenize) at the top of the Data page, and what they left behind ---- */
var dataTasksSeen = {}; /* job id -> its data_task, while the job is in the queue */

function dataJobs(s) {
  return ((s && s.jobs) || []).filter(function (j) {
    return j.data_task;
  });
}

function dataJobLine(j) {
  var t = j.data_task,
    queued = j.state === "PENDING",
    target = t.name ? ' <span class="muted">into</span> <b>' + esc(t.name) + "</b>" : "",
    when = queued ? "Waiting in the queue" : "Running for " + dur(j.elapsed_s);
  return (
    '<div class="dlprog"><div class="row"><span><b>' +
    esc(t.label) +
    "</b> " +
    esc(t.source) +
    target +
    '</span><span class="muted">' +
    esc(when) +
    " · job " +
    esc(j.id) +
    "</span></div>" +
    '<div class="bar wait"><i></i></div></div>'
  );
}

function renderDataJobs() {
  var box = $("#data-jobs");
  if (!box) return;
  var jobs = dataJobs(state);
  jobs.forEach(function (j) {
    dataTasksSeen[j.id] = j.data_task;
  });
  box.hidden = !jobs.length;
  box.innerHTML = jobs.length ? '<div class="datajobs-head">Running now</div>' + jobs.map(dataJobLine).join("") : "";
}

function dataTaskEnded(id, datasets) {
  var t = dataTasksSeen[id];
  delete dataTasksSeen[id];
  if (!t || t.action === "tokenize") return; /* tokenizing has its own message */
  var listed = (datasets || []).some(function (d) {
    return d.name === t.name;
  });
  if (t.name && listed) {
    toast(t.label + " finished (job #" + id + "): " + t.name + " is in the data list.", { ms: 9000 });
  } else if (t.name) {
    toast(
      t.label + " ended (job #" + id + ") but " + t.name + " is not in the data list. Open the job's log under Jobs.",
      {
        ms: 12000,
      },
    );
  } else {
    toast(t.label + " finished (job #" + id + "). The data list is up to date.", { ms: 9000 });
  }
}
