# Contributing

## Set up

```bash
module load bhaskera/1.0.0          # on a cluster with the shared install
git clone https://github.com/CDACIndia/ExaAI.git && cd ExaAI
export PYTHONPATH=$PWD/src
```

On your own machine, use Python 3.11 and run `pip install -e .` instead.

[docs/architecture.md](docs/architecture.md) shows how the parts fit together and where to make a change.

## How a change gets in

1. Make a branch from `main`, for example `git switch -c gateway-stop`. One branch does one thing.
2. Commit in small steps. The first line of a commit says what changes for the user or the code.
3. Open a pull request and fill in its form. GitHub runs the checks below.
4. Merge when every check has passed. Nobody pushes to `main` directly.
5. Shared installs get the change with the next release.

## Test

```bash
pip install pytest ruff==0.17.8
ruff check src scripts              # mistakes such as unused or undefined names
npx prettier@3.10.3 --write src/bhaskera/launcher/page      # lays out the dashboard's HTML, CSS and JavaScript
python -m pytest -q src             # tests that need a GPU skip themselves without one
```

GitHub runs `lint`, `launcher` (the dashboard and job tools without torch) and `everything` (all tests, torch on the CPU), and shows
how much of the code the tests reach on the run's summary page.

Run the full suite on a GPU node before asking for a merge. A change to training also needs a short GPU run against
`main` with the same recipe: compare step time, memory and the first losses.

## What a change needs

- Tests: a fix comes with a test that fails without it.
- No cluster names in `src/`. They belong in a cluster profile (`slurm/clusters/`).
- Short, plain help text, log lines and docs.
- New features follow [docs/new-feature-checklist.md](docs/new-feature-checklist.md).
- A choice that is hard to undo gets a short [decision note](docs/decisions/README.md).

- A line under `### Next` in [CHANGELOG.md](CHANGELOG.md) when people will notice the change. If `### Next` isn't there,
  add it above the newest date.

## Make a release

A release is a version tag: `v1.0.0` (27 December 2026), then `v1.0.1`. Before v1.0.0, releases were dated builds such as
`v1.0.0-2026-12-21`.

1. On a branch, run `python scripts/release.py prepare`. It gives the entries under `### Next` today's date. Merge that
   pull request.
2. Wait for the checks on `main` to pass, about 7 minutes.
3. On an up-to-date `main`, tag the version and push it: `git tag -a v<version> -m "ExaAI <version>"`, then
   `git push origin v<version>`.
4. GitHub checks the tag and publishes the release with the newest dated changelog entries.
5. On a login node with internet, as the owner of the shared install, run `bash scripts/update_central.sh`. It installs the
   newest release, and refuses a version that has not passed every check. A backup is kept, and it prints how to go back.

## Report a problem

Open an issue with the command, the recipe and the end of the job log. Security problems go through
[SECURITY.md](SECURITY.md).
