# 7. Keep MLflow runs in files, not in a database

## Decision

MLflow stores its runs as files in the run folder. SQLite is not used.

## Why

- Many jobs write at the same time, from different nodes, to a shared file system. SQLite depends on file locks, which are
  fragile there. With files, each run writes only to its own folder.
- Compute nodes and login nodes see the same files, so no MLflow server has to be running while a job trains.

## What it costs

- MLflow is slow at listing hundreds of runs from files. The dashboard starts MLflow with a cache for this
  ([`mlflow_cache.py`](../../src/bhaskera/launcher/mlflow_cache.py)).
- MLflow 3 only uses files when `MLFLOW_ALLOW_FILE_STORE` is set, so the module and the job scripts set it. If a later
  version drops files, the next choice is a small MLflow server for each user.
