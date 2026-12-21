# Adding a feature to ExaAI: where it has to go

A feature is finished when a user of the **central install** can reach it from the **dashboard**, it is on **GitHub** in a tagged release, and it has been
**run on the cluster**, not only unit-tested. Work through this list top to bottom. `test_integration.py` checks the parts a machine can check and fails
with a message that says what is missing.

## 1. The code and its tests
- [ ] The code, in `src/bhaskera/...`, with unit tests next to it (`tests/`).
- [ ] Anything that fails late (after the job waited in the queue) is also checked in `launcher/preflight.py`, so it fails on the login node in seconds.
- [ ] A setting a user may want is a field of the recipe (`config.py`) with a comment; the dashboard's custom-recipe form reads those comments.
- [ ] Cluster facts (paths, partitions, a CUDA toolkit) go in the **cluster profile** (`slurm/clusters/*.yaml`, `cluster_profile.py`), never in the code.

## 2. The command a user types
- [ ] A branch in `slurm/submit.sh` and its line in the header comment (`./submit.sh <thing> ...`).
- [ ] If it runs as a job: a new `slurm/<thing>.sbatch`, with comments a user can read. It must source `bhaskera-activate.sh` and set the offline variables.
- [ ] `slurm/install-bhaskera.sh` copies the new `.sbatch` (and any new helper script) into `share/kit`. `test_integration.py` fails if you forget.

## 3. The dashboard
- [ ] A kind in `launch.KINDS` (or a tool in `launch.TOOLS`) and its handler in `launch.py`. Validate every value the form sends; never build a shell string.
- [ ] A choice or button in `hub_ui.py` (`data-k="..."` in the Start dialog, or `data-tool="..."` in Tools), a card in the menu, and the form fields.
- [ ] Starting a job must answer at once (`_in_background`): the page must never wait for the login node.
- [ ] Tests in `tests/test_hub_*.py`, with a fake `run` so nothing is really submitted.

## 4. Proof on the cluster
- [ ] Run it for real on PARAM Rudra (a GPU node, `gpu-small` if `gpu-debug` is busy), with numbers, and a failure path on purpose (bad input, missing install).
- [ ] The full suite on a GPU node is green: `pytest src/bhaskera` (job script: see `RELEASE_TESTING.md`).
- [ ] A row in `RELEASE_TESTING.md`: what ran, and what is still open.

## 5. Ship it
There is one version number, 1.0.0, and one shared install on PARAM Rudra, `bhaskera/1.0.0`, which is updated in place. There are no per-feature version numbers and no new tags to make.

- [ ] `CHANGELOG.md`: a line for the feature under *The latest changes*.
- [ ] `slurm/modulefiles/bhaskera/1.0.0.lua`: the help text says what it can do now.
- [ ] `python scripts/release.py check` has no errors (it needs a clean git tree, so commit first).
- [ ] Push to `main`.
- [ ] On PARAM Rudra, as the maintainer account, on a login node with internet: `bash scripts/update_central.sh` switches the shared install to the latest `main` (it refuses if the new code needs different packages or if ExaAI jobs are running, and it keeps a dated backup to go back to).
- [ ] Try it as an ordinary user: `module load bhaskera`, then the feature from the dashboard.

## Habits that avoid the problems we hit
- **Never assume the login name is the Slurm account.** Use `launcher/account.py`.
- **Never use a fixed port.** Use `launcher/ports.py`: two users on one login node must not collide.
- **Anything that needs internet** (downloads, `evaluate prepare`) runs on a login node that has it: see `download_hosts` in the cluster profile.
- **Compute nodes have no internet and no C headers:** keep Hugging Face offline in job scripts, and see `install-vllm.sh` for the headers workaround.
- **Keep user-facing scripts readable**: plain names, comments that say what and why, no clever one-liners.
