# 2. Facts about a cluster stay in a profile

## Decision

Partitions, time limits, GPUs per node, GPU memory and the network interface are read from a small YAML file, the cluster
profile. Nothing under `src/` names a cluster, a partition or a node.

## Why

- The same code runs on another cluster after writing one file.
- One place to change when a partition or a limit changes.
- A cluster can have several kinds of GPU, each with its own partitions.

## What it costs

- A new cluster needs a profile before the checks are useful. Without one, the user names the partition and the
  partition's limits are not checked.
- A default that suits one cluster can't be written into the code, even when only one cluster uses it.

See [`cluster_profile.py`](../../src/bhaskera/launcher/cluster_profile.py) and the
[example profile](../../slurm/clusters/example.yaml).
