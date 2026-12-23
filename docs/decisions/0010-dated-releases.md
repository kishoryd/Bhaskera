# 10. Dated releases of 1.0.0, installed only when tested

## Decision

The version stays 1.0.0. A release is a dated build of it, such as `v1.0.0-2026-12-21`. A shared install is updated to a
release, and only when that commit passed every check on GitHub.

## Why

- People load one module, `bhaskera/1.0.0`, and their scripts keep working after an update.
- The date tells users and maintainers which build is installed and what changed since the last one.
- An error in a shared install stops everyone, so an untested build should not get there by accident.

## What it costs

- The version number does not show how large a change is. The [changelog](../../CHANGELOG.md) has to say it.
- An urgent fix also waits for the checks, about 7 minutes.
- The checks run without a GPU. A change to training or serving still needs a run on a cluster before it is merged.

See [`release.py`](../../scripts/release.py), [`update_central.sh`](../../scripts/update_central.sh) and
[CONTRIBUTING.md](../../CONTRIBUTING.md).
