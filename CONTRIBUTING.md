# Contributing

Thanks for helping with ExaAI. This page covers how to set up, how to test a change and what a change needs before it
is merged.

## Setting up

You need Python 3.11. On a cluster, the shared install already has every library:

```bash
module load bhaskera/1.0.0
git clone https://github.com/kishoryd/Bhaskera.git && cd Bhaskera
export PYTHONPATH=$PWD/src
```

On your own machine, `pip install -e .` installs the package and its dependencies. A GPU is only needed for the tests
that train.

## Running the tests

Most tests run on a laptop without a GPU:

```bash
PYTHONPATH=src python -m pytest -q src/bhaskera/launcher/tests src/bhaskera/data/tests src/bhaskera/utils/tests
```

Tests that need PyTorch, Ray or a GPU skip themselves when those are missing. Before asking for a merge, run the whole
suite on a GPU node of the cluster:

```bash
PYTHONPATH=src python -m pytest -q src
```

A change to training (the loop, parallelism, MoE, data loading, checkpoints) also needs a short GPU run that compares
it with `main` using the same recipe, with `data.deterministic: true` so both see the same batches. Report step time,
tokens per second, memory and the first losses for both.

## What a change needs

- **Tests.** A bug fix comes with a test that fails without it. A new feature comes with tests for its normal use and
  its edge cases.
- **No cluster names in the framework.** Partition names, module names, paths and node counts of a particular cluster
  belong in a cluster profile (`slurm/clusters/`), never in `src/`.
- **Plain writing.** Help text, log lines and docs are short and specific: say what happened and what to do next.
- **The checklist.** New features go through [docs/new-feature-checklist.md](docs/new-feature-checklist.md).
- **Small commits** with a message that says what changed and why.

## Reporting problems

Open an issue with the command you ran, the recipe, and the end of the job log. Security problems go through the
process in [SECURITY.md](SECURITY.md), not a public issue.
