# Contributing

## Set up

```bash
module load bhaskera/1.0.0          # on a cluster with the shared install
git clone https://github.com/kishoryd/Bhaskera.git && cd Bhaskera
export PYTHONPATH=$PWD/src
```

On your own machine, use Python 3.11 and run `pip install -e .` instead.

## Test

```bash
python -m pytest -q src             # tests that need a GPU skip themselves without one
```

Run the full suite on a GPU node before asking for a merge. A change to training also needs a short GPU run against
`main` with the same recipe: compare step time, memory and the first losses.

## What a change needs

- Tests: a fix comes with a test that fails without it.
- No cluster names in `src/`. They belong in a cluster profile (`slurm/clusters/`).
- Short, plain help text, log lines and docs.
- New features follow [docs/new-feature-checklist.md](docs/new-feature-checklist.md).

## Report a problem

Open an issue with the command, the recipe and the end of the job log. Security problems go through
[SECURITY.md](SECURITY.md).
