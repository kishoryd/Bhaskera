# 3. Check before the queue, and again before training

## Decision

`submit.sh` checks the recipe on the login node and refuses to submit one that would fail. When the job starts, every node
is checked before training begins.

## Why

- A job can wait hours in the queue. A wrong path or a model that doesn't fit should be found before that.
- A faulty GPU otherwise shows up minutes later as an error on some other node.
- The node check names the faulty node, and later jobs keep away from it.

## What it costs

- Submitting takes a few seconds longer, and each job spends a short time checking its nodes.
- The memory check is an estimate. `SKIP_PREFLIGHT=1` submits anyway, from the terminal only.
- Checks on the login node must work without a GPU, so they read files instead of loading the model.

See [`preflight.py`](../../src/bhaskera/launcher/preflight.py) and
[`nodecheck.py`](../../src/bhaskera/launcher/nodecheck.py).
