# Architecture

How ExaAI is put together, for people who change it. To use it, read the
[user guide](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/). The reasons behind the main choices are in
the [decision notes](decisions/README.md).

## The whole picture

```mermaid
flowchart LR
    B[Browser<br/><i>laptop</i>] -->|SSH tunnel| D[Dashboard<br/><i>login node</i>]
    D --> S[submit.sh<br/><i>login node</i>]
    S -->|Slurm| T[Training job<br/><i>compute nodes</i>]
    T --> R[(Run folder<br/><i>shared files</i>)]
    R --> C[Chat server<br/><i>compute node</i>]
    P[Your program<br/><i>laptop</i>] -->|SSH tunnel| G[Gateway<br/><i>login node</i>]
    G --> C
```

The dashboard starts every job through `submit.sh`, the same script people use in a terminal. That includes the chat server.
It shows progress by reading the run folder, Slurm and the running jobs.

There is no central server and no database. Each user runs their own dashboard, jobs are ordinary Slurm jobs, and
results are files on the shared file system.

## A training job from start to end

| Step | What happens | Where |
|---|---|---|
| 1 | Models and datasets named in the recipe are downloaded, because compute nodes have no internet | [`launcher/fetch.py`](../src/bhaskera/launcher/fetch.py) |
| 2 | The cluster profile gives the partition, GPUs per node, memory and network interface | [`launcher/cluster_profile.py`](../src/bhaskera/launcher/cluster_profile.py) |
| 3 | The job is checked against the partition's limits, and the recipe against the model, the data and the GPU memory | [`launcher/qos.py`](../src/bhaskera/launcher/qos.py), [`launcher/preflight.py`](../src/bhaskera/launcher/preflight.py) |
| 4 | Slurm starts the job, and every node is checked before training | [`slurm/train.sbatch`](../slurm/train.sbatch), [`launcher/nodecheck.py`](../src/bhaskera/launcher/nodecheck.py) |
| 5 | Ray starts on all nodes, and the driver asks it for one worker per GPU | [`launcher/train.py`](../src/bhaskera/launcher/train.py) |
| 6 | Each worker loads the model, spreads it over the GPUs and trains | [`launcher/worker.py`](../src/bhaskera/launcher/worker.py) |
| 7 | Checkpoints, metrics and the finished adapter are written to the run folder | [`trainer/checkpointing.py`](../src/bhaskera/trainer/checkpointing.py), [`utils/loggers/`](../src/bhaskera/utils/loggers) |
| 8 | If the job fails, the log is explained in plain words. After a node fault the job is submitted again without that node | [`launcher/diagnose.py`](../src/bhaskera/launcher/diagnose.py), [`launcher/autorestart.py`](../src/bhaskera/launcher/autorestart.py) |

Steps 1 to 3 run on the login node, started by [`slurm/submit.sh`](../slurm/submit.sh). The rest runs inside the job.

The worker picks one of three training loops:

| Recipe | Loop |
|---|---|
| `strategy: ddp` or `fsdp` | [`trainer/loop.py`](../src/bhaskera/trainer/loop.py) |
| `strategy: pipeline` | [`trainer/pipeline_loop.py`](../src/bhaskera/trainer/pipeline_loop.py) |
| `model.kind: image_classifier` | [`trainer/vision_loop.py`](../src/bhaskera/trainer/vision_loop.py) |

## The code

Everything is under `src/bhaskera/`.

| Folder | What it does |
|---|---|
| [`config.py`](../src/bhaskera/config.py) | Every recipe setting, with its default and its checks |
| [`data/`](../src/bhaskera/data) | Reads datasets, renders chat formats, tokenises, packs |
| [`models/`](../src/bhaskera/models) | Loads Hugging Face models, adds LoRA and 4-bit loading |
| [`distributed/`](../src/bhaskera/distributed) | DDP, FSDP, pipeline, expert and context parallelism, sharded checkpoints |
| [`trainer/`](../src/bhaskera/trainer) | The training loops, optimisers, evaluation during training |
| [`utils/`](../src/bhaskera/utils) | MLflow logging, throughput and GPU readings |
| [`launcher/`](../src/bhaskera/launcher) | Everything around training: commands, checks, dashboard, serving, gateway |
| [`plugins/`](../src/bhaskera/plugins) | Extra optimisers, chosen by name in the recipe |
| [`inference/`](../src/bhaskera/inference) | The engine behind the `bhaskera-infer` command |

Outside `src/`, [`slurm/`](../slurm) holds the job scripts, recipes and cluster profiles that are copied into a user's run
folder, and [`configs/`](../configs) holds complete example recipes.

`launcher` calls the other folders. They should not call `launcher`, so that training can be read and tested without
Slurm or the dashboard. One file still does: `trainer/pipeline_loop.py` uses `launcher/export.py` to save the adapter.
Most of `launcher` works without PyTorch, because it runs on login nodes. Tests check both rules on every pull request.

## The dashboard

`bhaskera-dashboard ray` starts a small web server on the login node, which the user opens through an SSH tunnel.

| Part | File |
|---|---|
| Web server, and links to each job's Ray Dashboard and to MLflow | [`launcher/ray_hub.py`](../src/bhaskera/launcher/ray_hub.py) |
| Who may connect | [`launcher/hub_guard.py`](../src/bhaskera/launcher/hub_guard.py) |
| What the page shows, read from Slurm, job logs and MLflow | [`launcher/hub_state.py`](../src/bhaskera/launcher/hub_state.py) |
| Starting jobs from a form | [`launcher/launch.py`](../src/bhaskera/launcher/launch.py) |
| The page itself | [`launcher/page/`](../src/bhaskera/launcher/page), joined by [`launcher/hub_ui.py`](../src/bhaskera/launcher/hub_ui.py) |
| One dashboard for several people on one account | [`launcher/join.py`](../src/bhaskera/launcher/join.py) |

The page asks for `/api/state` every few seconds and draws what comes back. Opening it does not slow a job down.

## Serving

`./submit.sh serve` starts a chat server as a Slurm job. [`launcher/serve_pick.py`](../src/bhaskera/launcher/serve_pick.py)
suggests an engine and the number of GPUs.

| Engine | Used for | File |
|---|---|---|
| Ray Serve | Trying a model from the dashboard, tuned and base side by side | [`launcher/serve_ray.py`](../src/bhaskera/launcher/serve_ray.py) |
| vLLM | Many users, long conversations, models larger than one node, and every model shared with API keys | [`launcher/serve_vllm.py`](../src/bhaskera/launcher/serve_vllm.py) |

The [gateway](../src/bhaskera/launcher/gateway.py) checks each person's API key and limits and passes the request to the
least busy chat server. [Sharing a model](sharing.md) explains how to use it.

## Where things are kept

| What | Where |
|---|---|
| Recipes, checkpoints, tokenised data, logs | The run folder, next to `submit.sh` |
| Runs, metrics, adapters, registered models | `mlflow-runs/` in the run folder |
| People, API keys (hashed) and usage | `~/.bhaskera/share/` |
| Ports and faulty nodes | `.bhaskera/` in the run folder or the home folder |
| Facts about the cluster | A cluster profile, for example [`slurm/clusters/example.yaml`](../slurm/clusters/example.yaml) |

[`paths.py`](../src/bhaskera/paths.py) decides these places. Ask it instead of building a path yourself.

## Where to make a change

| To add | Start in |
|---|---|
| A recipe setting | `config.py`, then `launcher/preflight.py` if a wrong value would only fail inside the job |
| A dataset format | `data/formats/builtins.py` |
| An optimiser | `plugins/optimizers/` |
| A dashboard page or button | `launcher/page/`, and `launcher/launch.py` if it starts a job |
| Another cluster | A profile in `slurm/clusters/`. No code changes |

The [feature checklist](new-feature-checklist.md) lists what else a new feature needs.
