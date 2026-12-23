# New feature checklist

A feature is done when a user of the shared install can reach it from the dashboard and it has run on the cluster.
`test_integration.py` checks the parts a machine can check.

## Code
- [ ] Code in `src/bhaskera/` with unit tests next to it.
- [ ] A user setting is a recipe field in `config.py`, with a comment.
- [ ] Anything that would fail after the job has queued is also checked in `launcher/preflight.py`.
- [ ] Cluster facts go in a cluster profile (`slurm/clusters/`), never in `src/`.

## Command
- [ ] A branch in `slurm/submit.sh`.
- [ ] A job runs from its own `slurm/<name>.sbatch`, copied into the kit by `slurm/install-bhaskera.sh`.

## Dashboard
- [ ] A kind or tool in `launch.py`, a button in `launcher/page/`, and tests in `tests/test_hub_*.py`.
- [ ] Validate every value the form sends. Never build a shell command from it.

## Proof
- [ ] A real run on a GPU node, with numbers, plus one failure on purpose.
- [ ] `pytest src/bhaskera` passes on a GPU node.

## Ship
- [ ] Update the module help in `slurm/modulefiles/bhaskera/1.0.0.lua`.
- [ ] Add a line under `### Next` in `CHANGELOG.md`.
- [ ] Make a release and update the shared install ([CONTRIBUTING.md](../CONTRIBUTING.md)), then try the feature as an ordinary user.

## Habits
- Get the Slurm account from `launcher/account.py` and ports from `launcher/ports.py`. Never assume either.
- Compute nodes have no internet: downloads run on a login node that has it.
- Keep user-facing scripts readable.
