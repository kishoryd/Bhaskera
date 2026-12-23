# 4. After a node fault, submit the job again without that node

## Decision

When a job fails, its log is read. If the cause is a node (a GPU error, the network, a node that went down), the same job is
submitted again with that node excluded, and it continues from the last complete checkpoint. For any other cause it is not
restarted.

## Why

- Running out of memory, a full disk or a wrong recipe would only fail again.
- Slurm's own requeue can't be told to avoid a node once the job's script has stopped, so the job could get the same faulty
  node back. Requeue is only used when submitting again isn't possible.

## What it costs

- The run continues under a new job number.
- The steps since the last checkpoint are done again.
- To prevent endless restarts, a job is restarted at most twice, and not when it saved nothing new since the last restart.

See [`autorestart.py`](../../src/bhaskera/launcher/autorestart.py).
