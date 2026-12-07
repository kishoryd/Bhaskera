<p align="left"><img src="docs/logo/exaai-logo.svg" alt="ExaAI, powered by Bhaskera" width="330"></p>

# ExaAI

*Powered by Bhaskera.*

ExaAI fine-tunes large language models on Slurm GPU clusters. A run is described in one YAML recipe (model, data and
parallelism) and submitted with one command. ExaAI starts Ray on the allocated nodes, trains LoRA, QLoRA or full fine-tunes,
writes checkpoints and logs every run to MLflow. Vision-language and audio models are supported.

It has been run on PARAM Rudra (2 × A100 80 GB per node) on 8 to 128 nodes, with models from 14B to 235B parameters. All
cluster-specific settings live in a small [cluster profile](#other-clusters).

**Version 1.0.0** · Python 3.11 · PyTorch 2.6 · transformers 4.57

- Full guide: <https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/>
- Every command, flag, recipe setting and environment variable: [Command Reference](docs/cli.md)

![ExaAI architecture](docs/architecture.svg)

## Contents

- [Quick start](#quick-start)
- [Commands](#commands)
- [Models and data](#models-and-data)
- [Recipes](#recipes)
- [Parallelism](#parallelism)
- [Images, video and audio](#images-video-and-audio)
- [Dashboard](#dashboard)
- [Serving and evaluation](#serving-and-evaluation)
- [Where files are written](#where-files-are-written)
- [Other clusters](#other-clusters)
- [Install](#install)
- [Security](#security)
- [Troubleshooting](#troubleshooting)
- [Known limits](#known-limits)

## Quick start

On a cluster with the shared install:

```bash
module load bhaskera
mkdir -p ~/bhaskera-runs && cp -r $BHASKERA_KIT/. ~/bhaskera-runs/ && cd ~/bhaskera-runs

./submit.sh recipes/qwen3-14b-qlora-ddp.yaml 8 1     # recipe, nodes, hours
```

`submit.sh` checks the recipe on the login node (model files, libraries, data, GPU memory), picks the partition and submits
the job. A first job runs 10 steps, so a problem shows up within minutes.

To install your own copy, see [Install](#install).

## Commands

The dashboard runs the same commands as the terminal. [docs/cli.md](docs/cli.md) documents every option.

| Command | Purpose |
|---|---|
| `./submit.sh <recipe> <nodes> [hours]` | Submit a training job; modes `tokenize`, `resume`, `serve`, `eval`, `judge`, `tool`, `recommend` |
| `bhaskera-tokenize` | Build the tokenised cache a recipe trains on |
| `bhaskera-data inspect\|clean\|convert\|dedupe\|filter\|split` | Check, clean and convert data files; mask personal data |
| `bhaskera-preflight` | Check a recipe before it is queued |
| `bhaskera-evaluate run\|prepare\|init-task\|review\|show\|where\|media` | Benchmark a tuned model against its base model |
| `bhaskera-sweep plan\|submit\|report` | Hyperparameter sweeps, ranked by result |
| `bhaskera-dashboard ray\|start\|stop\|status\|tunnel\|ssh-config\|portal` | The ExaAI dashboard, MLflow and the SSH tunnel |
| `bhaskera-nodes list\|exclude\|forget`, `bhaskera-diag`, `bhaskera-diagnose` | Faulty nodes and failed-job diagnosis |
| `bhaskera-infer` | Generate text with a model and adapter on one GPU |
| `bhaskera-train` | The training program run inside the Slurm job |
| `python -m bhaskera.launcher.register add\|list\|resolve\|show` | Model registry: names, versions and aliases |
| `python -m bhaskera.launcher.export merge\|adapter\|full` | Export a merged Hugging Face model folder |
| `python -m bhaskera.launcher.serve` | Chat server on Ray Serve, vLLM, SGLang or Transformers |
| `python -m bhaskera.launcher.judge run`, `codetests run` | LLM-as-judge and sandboxed code tests |

The Command Reference also lists all [recipe settings](docs/cli.md#recipe-settings) and
[environment variables](docs/cli.md#environment-variables).

## Models and data

Compute nodes have no internet, so models and data must be on disk before a job starts. A recipe can name them by their
Hugging Face address (`model.name: Qwen/Qwen3-14B`, `data.train_path: hf://owner/dataset`); `./submit.sh` then downloads
them on a node with internet. `python -m bhaskera.downloads get` does the same by hand.

Supported file types are JSONL, JSON, CSV, TSV, Parquet, Arrow and plain text. `data.format` sets the layout: `chatml`,
`alpaca`, `sharegpt`, `prompt_completion`, `dolly`, `qa`, `scored_response`, `tool_calling` or `reasoning`.

```bash
./submit.sh tokenize recipes/tokenize-chatml.yaml    # prints the two cache paths for your recipe
./submit.sh recipes/qwen3-14b-qlora-ddp.yaml 8 12
```

Tokenised data is tied to the tokenizer that produced it. Data prepared for one model family is refused for another, before
the job is queued; models of the same family (for example Qwen3-14B and Qwen3-30B-A3B) share data.

## Recipes

`slurm/recipes/` contains 24 tested recipes for Qwen3-14B, Qwen3-30B-A3B, Llama 3.3 70B, Mistral Large 123B,
Qwen3-235B-A22B and the BharatGen Param models, each with its measured throughput in the header. `configs/` has starter
configs for every parallelism and modality; `configs/config.yaml` lists every option. Unknown keys are reported with the
closest valid name.

`./submit.sh recommend <model>` suggests a method, parallelism, node count and recipe from the model size, GPU memory and
the measured benchmarks.

## Parallelism

| Strategy | Use it for |
|---|---|
| QLoRA + DDP | Dense models up to about 123B; the fastest option at every node count |
| DDP | Models that fit on one GPU |
| Pipeline | Mixture-of-experts and very large dense models |
| FSDP2 / HSDP | Models that fit no other way; slower, as weights cross the network every step |

With DDP, two further options are available:

- `training.distributed.expert_parallel: N` spreads the experts of a mixture-of-experts model over N GPUs. On
  Qwen3-30B-A3B it cut memory from 61.6 GB to 34.6 GB per GPU and doubled step speed at the same loss.
- `training.distributed.context_parallel: N` splits long sequences over N GPUs to save memory (Qwen3-14B at 8,192 tokens:
  41 GB instead of 55 GB per GPU). It is experimental and enabled with `BHASKERA_EXPERIMENTAL=1`.

Invalid combinations are refused on the login node, before the job waits in the queue. With LoRA only adapter gradients
cross the network, so DDP, QLoRA and Pipeline scale almost linearly: Qwen3-14B with QLoRA trains one epoch of 1.24B
tokens in 49 minutes on 128 nodes at 34% MFU.

## Images, video and audio

Qwen3-VL (image, video) and Qwen2.5-Omni (audio) train with DDP, FSDP2 or HSDP using the same recipes and job scripts.
Media files are decoded during training. Pipeline, QLoRA and sequence packing are not yet available for these models.
See [docs/multimodal/README.md](docs/multimodal/README.md).

## Dashboard

```bash
bhaskera-dashboard ray
```

The command prints one SSH command to run on your laptop; then open <http://localhost:8265>. The dashboard is private to
your user and runs on a login node with internet access.

The side menu has one page per task; each page's actions are in its header.

- **Home:** what needs attention, recent runs and the cluster at a glance.
- **Jobs:** every job with live loss, MFU, GPU load, progress and logs; cancel, resume or open a job in MLflow.
- **Datasets:** registered data versions, Hugging Face downloads and data preparation.
- **Training:** create a recipe for a language or vision-language model, check it and start it.
- **Evaluation:** benchmark trained, base or your own models and compare their scores.
- **Models:** registered models, export and registration.
- **Deploy:** start a chat server on Ray Serve, vLLM, SGLang or Transformers and chat with the model.
- **Cluster:** free nodes per partition, where a job can start now, and faulty nodes.
- **MLflow:** every run's metrics and artifacts.

`BHASKERA_HUB_LAUNCH=0` disables starting jobs from the dashboard.

## Serving and evaluation

- **Serve:** `./submit.sh serve --run <run id>` starts a chat server with Ray Serve. `--engine vllm|sglang|transformers|auto`
  selects another engine and `--nodes N` serves across nodes. vLLM and SGLang are installed once with `install-vllm.sh` and
  `install-sglang.sh`.
- **Benchmark:** `./submit.sh eval --run <run id>` runs standard tests on the tuned and base model.
  `evaluate init-task` turns a question/answer file into a custom test; `evaluate review` shows what tuning fixed and broke.
- **Judge:** `./submit.sh judge --run <run id> --judge-model <folder> --mode pairwise|rubric|code` scores answers with a
  stronger model, or runs generated code in a sandbox.
- **Export:** `python -m bhaskera.launcher.export merge --run <run id> --out <folder>` writes a standard Hugging Face model folder.
- **Resume:** `./submit.sh resume --run <run id>` continues from the last checkpoint; `--step N` picks an earlier one.
- **Fault recovery:** a job stopped by a node fault requeues itself without that node and resumes from its last checkpoint
  (at most twice; `BHASKERA_AUTO_RESTART=0` disables it).
- **Sweeps:** `bhaskera-sweep plan|submit|report sweep.yaml` runs a grid or random search within your Slurm limits.

## Where files are written

Everything you create stays in your run folder (the folder holding `submit.sh`): `recipes/`, `checkpoints/`, `cache/`,
`logs/`, `tasks/`, `mlflow-runs/` and `.bhaskera/`. Nothing is written to the shared install. Without a run folder,
`~/bhaskera-runs` is created from the shared kit. `MLFLOW_TRACKING_URI` overrides the MLflow location.

Shared models and data (`BHASKERA_MODELS`, `BHASKERA_DATA`) are read-only copies maintained by the administrators.

## Other clusters

Cluster-specific settings (partitions and time limits, GPUs and memory, CPUs per node, network interface) are kept in a
cluster profile:

```bash
cp slurm/clusters/example.yaml .bhaskera/cluster.yaml
python -m bhaskera.launcher.cluster_profile show
```

Without a profile, `submit.sh` uses `$BHASKERA_PARTITION` and the hours given. To set up a shared install on a new cluster,
see [Setting Up on Another Cluster](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/new-cluster/).

## Install

```bash
git clone https://github.com/kishoryd/Bhaskera.git && cd Bhaskera
BHASKERA_CUDA=12.4 bash setup.sh
source .venv/bin/activate
uv pip install -r slurm/requirements-paramrudra.lock
export BHASKERA_DIR=$PWD
```

For a shared install, `slurm/install-bhaskera.sh` builds the environment and `slurm/modulefiles/` provides the Lmod
modulefile. `scripts/update_central.sh` updates an existing shared install in place, with a backup of the previous
version. Set `WITH_ENGINES=1` to install vLLM and SGLang as well.

## Security

The dashboard is private to your user. MLflow and the Ray Dashboard listen on the local machine only, and the Ray Dashboard
is read-only through the dashboard. See [SECURITY.md](SECURITY.md).

## Troubleshooting

- **"Invalid account" when submitting.** Set the Slurm account to use: `export SLURM_ACCOUNT=<account>`.
- **"Connection refused" in the tunnel window.** The page is still starting. If it persists, run
  `bhaskera-dashboard ray --info` and use the command it prints.
- **"device-side assert triggered" at the first step.** The data was prepared for another model's tokenizer. Prepare it
  again for this model.
- **A different tunnel command inside `screen` or `tmux`.** Run `module load bhaskera` in that shell, or pass
  `--login-node <address>` once.
- **`module load` reports an unknown module.** Run `module --ignore_cache load bhaskera`.

## Known limits

- Mixture-of-experts models are slow outside Pipeline and expert parallelism; the BharatGen MoE models run under FSDP only.
- Context parallelism is experimental and slower than DDP.
- SGLang serves text only; multimodal models are served with Ray Serve or vLLM (0.11 or newer for Qwen3-VL).
- The code-test sandbox needs Linux user namespaces; `BHASKERA_CODETEST_ISOLATION=required` refuses to run without them.
- DDP needs the full model on each GPU; Qwen3-235B does not fit with QLoRA.

## License

© 2026 C-DAC. All rights reserved. Release history: [CHANGELOG.md](CHANGELOG.md).
