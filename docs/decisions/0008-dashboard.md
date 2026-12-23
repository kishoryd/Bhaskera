# 8. The dashboard is one plain page that starts jobs through submit.sh

## Decision

The dashboard is served by Python's own web server as a single HTML page, without a JavaScript framework or a build step.
Its forms run the same `submit.sh` as the terminal.

## Why

- It is opened through an SSH tunnel, so the page must not fetch anything from other sites.
- Nothing extra to install or build on a cluster.
- A job started from the page gets the same checks as one started from the terminal, and there is one path to test.
- A login node is shared, and any user on it can reach a local port. Connections from other users are refused, form values are
  checked, and a form never becomes a shell command.

## What it costs

- The JavaScript files share one scope, and their order matters. The order is listed in
  [`hub_ui.py`](../../src/bhaskera/launcher/hub_ui.py).
- Everything a framework would offer, such as tables and dialogs, is written by hand.
- Data files are read in a separate process ([`peek.py`](../../src/bhaskera/launcher/peek.py)), because a crash while reading
  one would otherwise close the dashboard.

See [`launch.py`](../../src/bhaskera/launcher/launch.py) and [`hub_guard.py`](../../src/bhaskera/launcher/hub_guard.py).
