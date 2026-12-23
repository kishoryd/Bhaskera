# 1. Slurm gives the nodes, Ray runs inside the job

## Decision

Every job is an ordinary Slurm job. Inside it, the job starts its own Ray cluster on its nodes, and that cluster ends with
the job.

## Why

- Slurm already decides who gets which node, for how long, and which account pays.
- Ray places one worker on each GPU, streams the data to them and stops all of them when one fails.
- One Ray cluster per job means that two jobs never affect each other, and nobody has to look after a permanent service.

## What it costs

- Ray has to start on every node before each training run.
- A Ray Dashboard only shows its own job. The ExaAI dashboard brings them together
  ([`ray_hub.py`](../../src/bhaskera/launcher/ray_hub.py)).
