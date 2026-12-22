<div align="center">

<img src="docs/logo/exaai-logo.svg" alt="ExaAI" width="340">

Fine-tune language and multimodal models on Slurm GPU clusters. Built on [Bhaskera](https://github.com/dcll-iiitd/Bhaskera).

[![Version](https://img.shields.io/badge/version-1.0.0-0f62fe?labelColor=161616)](#whats-new-in-100)
[![Python](https://img.shields.io/badge/python-3.11-0f62fe?labelColor=161616)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8-0f62fe?labelColor=161616)](#installation)
[![transformers](https://img.shields.io/badge/transformers-5.25-0f62fe?labelColor=161616)](#models)

[Quick start](#quick-start) · [Installation](#installation) · [Performance](#performance) · [Monitoring](#monitoring) · [Models](#models) ·
[User guide](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/)

</div>

ExaAI trains LoRA, QLoRA and full fine-tunes from one YAML recipe. `./submit.sh` checks the recipe on the login node,
picks a partition and submits the job; the job starts Ray on its nodes, trains, writes checkpoints and logs the run to
MLflow. A web dashboard does the same from the browser.

It has been run on PARAM Rudra (2 × A100 80 GB per node) from 8 to 128 nodes, with models from 14B to 235B parameters,
and tested on H100. Partitions, GPUs and network settings live in a [cluster profile](#other-clusters), not in the code.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-exaai-dark.svg">
  <img alt="Recipe, check, train, serve. A node fault requeues the job without that node." src="docs/assets/hero-exaai-light.svg" width="100%">
</picture>

## What's new in 1.0.0

- transformers 5.25 and PyTorch 2.8. Mixture-of-experts models train 3.6× faster under DDP (Qwen3-30B-A3B).
- GPU-aware recipes: choose the GPU first and the recommendation, recipe and partition follow it.
- Images, video and audio (Qwen3-VL, Qwen2.5-Omni) and image classification (ViT, DINOv2).
- Indian-language models: BharatGen Param and Sarvam. MoE models that bring their own code run their experts in one
  batch, so Sarvam-30B trains 3.8× faster and Param2-17B about 8% faster.

## Quick start

On a cluster where ExaAI is installed:

```bash
module load bhaskera
mkdir -p ~/bhaskera-runs && cp -r $BHASKERA_KIT/. ~/bhaskera-runs/ && cd ~/bhaskera-runs

./submit.sh tokenize recipes/tokenize-chatml.yaml        # prepare the data once
./submit.sh recipes/qwen3-14b-qlora-ddp.yaml 8 1         # recipe, nodes, hours
```

The first job runs 10 steps, so a problem shows up within minutes. Watch it with `bhaskera-dashboard ray`, which prints
an SSH command for your laptop; then open <http://localhost:8265>.

## Installation

Pick the case that matches your cluster. Each link is a step-by-step guide.

| Situation | Guide |
|---|---|
| ExaAI is installed on your cluster | [Load the module](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/installation/#option-a-module-recommended) |
| A shared install, but no `module` command | [Use the shared install without modules](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/installation/#option-a-without-modules) |
| Slurm, but no shared install (no administrator needed) | [Install your own copy](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/installation/#option-b-your-own-installation) |
| No Slurm: one GPU machine or several | [Run without Slurm](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/installation/#option-c-without-slurm) |
| You run a cluster and want one install for all users | [Set up a shared install](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/new-cluster/) |

Your own copy, in short (Linux x86-64, NVIDIA driver for CUDA 12):

```bash
git clone https://github.com/kishoryd/Bhaskera.git && cd Bhaskera
BHASKERA_CUDA=12.8 bash setup.sh                       # BHASKERA_CUDA is needed only on a machine without a GPU
source .venv/bin/activate
uv pip install -r slurm/requirements-paramrudra.lock   # the versions every benchmark used
export BHASKERA_DIR=$PWD
```

## Performance

LoRA at 4,096 tokens on PARAM Rudra (2 × A100 80 GB PCIe per node, InfiniBand). MFU per GPU for the fastest strategy of
each model; memory is the peak per GPU. The chart also gives the tokens per second of the whole job: Qwen3-14B goes from
27,900 on 8 nodes to 441,000 on 128.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/chart-mfu-dark.svg">
  <img alt="MFU per GPU at 8 and 128 nodes for the fastest strategy of each model" src="docs/assets/chart-mfu-light.svg" width="100%">
</picture>

| Model | Strategy | 8 nodes | 32 nodes | 128 nodes | Memory |
|---|---|---:|---:|---:|---:|
| Qwen3-14B | QLoRA + DDP | 36.0% | 35.7% | 35.6% | 14 GiB |
| Qwen3-30B-A3B (MoE) | DDP | 16.5% | 16.2% | 15.9% | 61 GiB |
| Llama-3.3-70B | QLoRA + DDP | 38.4% | 37.7% | 36.0% | 49 GiB |
| Mistral-Large-123B | QLoRA + DDP | 39.3% | 39.0% | 39.0% | 78 GiB |
| Qwen3-235B-A22B (MoE) | Pipeline | – | 9.3% | 10.1% | 38 GiB |

Indian models on 1 node (2 × A100). For the MoE models, the gold bar is the model's own expert loop; ExaAI runs the
experts in one batch, which makes Sarvam-30B 3.8× faster. More in [Benchmarks](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/benchmarks/).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/chart-indic-dark.svg">
  <img alt="Seconds per step on 1 node for Sarvam-1, Sarvam-M, Param2-17B, Sarvam-30B and Sarvam-105B" src="docs/assets/chart-indic-light.svg" width="100%">
</picture>

## Choosing a strategy

| Strategy | When |
|---|---|
| QLoRA + DDP | Dense models up to about 123B. Fastest at every node count |
| DDP | The model fits on one GPU. Also the best choice for Qwen3-30B-A3B |
| Pipeline | Very large models. Fastest for Qwen3-235B-A22B |
| FSDP2 / HSDP | Only when nothing else fits. Weights cross the network every step |

`./submit.sh recommend <model>` picks one for your GPU. Under DDP, `training.distributed.expert_parallel: N` spreads MoE
experts over N GPUs (Qwen3-30B-A3B: 34.6 GB instead of 61.6 GB per GPU, twice as fast). Context parallelism is
experimental (`BHASKERA_EXPERIMENTAL=1`).

## Data

Data is tokenised once, then any number of training runs use it. Describe your files in a tokenise recipe
(`recipes/tokenize-chatml.yaml` is a ready one):

```yaml
model:
  name: Qwen/Qwen3-14B                 # a Hugging Face name or a local folder
data:
  train_path: data/train.jsonl         # or hf://owner/dataset
  val_path: data/val.jsonl             # optional
  format: chatml
```

`./submit.sh tokenize <recipe>` prints two folders; put them in `data.tokenized_path` and `data.val_tokenized_path` of
the training recipe. Models of the same family share tokenised data; a different model family is refused.

| `data.format` | Columns in each row |
|---|---|
| `chatml` | `messages`: a list of `{role, content}` |
| `sharegpt` | `conversations`: a list of `{from, value}` |
| `alpaca` | `instruction`, optional `input`, `output` |
| `dolly` | `instruction`, optional `context`, `response` |
| `prompt_completion` | `prompt`, `completion` |
| `qa` | `question`, `answer`, optional `context` |
| `tool_calling` | `messages` with tool calls and tool results |
| `reasoning` | `prompt`, `reasoning`, `answer` (or `messages` with a `reasoning_content` field) |
| `scored_response` | `prompt`, `response`, `score`; only rows at or above `min_score` are trained on |

Other column names are mapped with `data.format_options` (for example `messages_field: conversation`); see the [Data Format](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/data/) guide.

Files can be JSONL, JSON, CSV, TSV, Parquet, Arrow or plain text. Hugging Face names are downloaded by `submit.sh`
before the job starts.

### Data versions

Register a data folder or file under a name, and ExaAI records a version number and a fingerprint of its content. Every
training run on registered data is tagged with that version, so you can always tell which data made a model.

```bash
python -m bhaskera.dataversions add --name support --path data/train.jsonl --note "first cut"
python -m bhaskera.dataversions list
python -m bhaskera.dataversions verify support:1
```

Registering changed files gives the next version; old versions are kept. A run on registered data that has changed since
is refused until you register it again. In the dashboard, **Register data** does the same.

## Monitoring

| Where | What it shows |
|---|---|
| Job log | One line per step: loss, tokens per second, MFU and memory, plus a summary of all nodes every 10 steps |
| MLflow | Every run's loss, learning rate, eval loss and GPU and host curves, kept after the job ends; compare runs side by side |
| Ray Dashboard | The running job: every node with its CPU, memory and per-GPU load, and the log of each worker |
| Prometheus and Grafana | GPU, CPU and memory over time for every node, as charts inside the Ray Dashboard |

`bhaskera-dashboard ray` opens all of them from one page: each running job links to its Ray Dashboard and its charts, and
MLflow is one click away. MLflow records live in `~/mlflow-runs`, and `bhaskera-dashboard start` runs MLflow on its own.
The charts appear when Prometheus and Grafana are installed next to ExaAI (`install-observability.sh`); without them the
Ray Dashboard still lists every node. More in [Monitoring](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/monitoring/).

## Commands

| Command | Purpose |
|---|---|
| `./submit.sh <recipe> <nodes> [hours]` | Train. Other modes: `tokenize`, `resume`, `serve`, `eval`, `judge`, `tool`, `recommend` |
| `bhaskera-dashboard ray` | The web dashboard and MLflow, with the SSH tunnel command |
| `bhaskera-data` | Inspect, clean, convert, deduplicate, filter and split data; mask personal data |
| `bhaskera-preflight` | Check a recipe without submitting it |
| `bhaskera-evaluate` | Benchmark a tuned model against its base model |
| `bhaskera-sweep` | Hyperparameter sweeps |
| `bhaskera-nodes`, `bhaskera-diagnose` | Faulty nodes and failed jobs |
| `python -m bhaskera.launcher.export merge` | Write a merged Hugging Face model folder |

Every command, option, recipe setting and environment variable is in the [Command Reference](docs/cli.md).

## Serving, evaluation and recovery

- `./submit.sh serve --run <id>` starts a chat server (Ray Serve; `--engine vllm|sglang|transformers`).
- `./submit.sh eval --run <id>` scores the tuned and the base model on standard tests; `judge` scores answers with a
  stronger model or runs generated code in a sandbox.
- `./submit.sh resume --run <id>` continues from the last checkpoint.
- A job stopped by a faulty node requeues itself without that node and resumes, at most twice
  (`BHASKERA_AUTO_RESTART=0` turns it off).

## Models

Any model that loads with `AutoModelForCausalLM`, including `trust_remote_code` models. Tested in this release:

| Model | Type | Strategies |
|---|---|---|
| Qwen3-14B | dense | DDP, QLoRA, FSDP, HSDP, Pipeline |
| Qwen3-30B-A3B | MoE | DDP, QLoRA, FSDP, HSDP, Pipeline |
| Llama-3.3-70B | dense | QLoRA, FSDP, HSDP, Pipeline |
| Mistral-Large-123B | dense | QLoRA, FSDP, HSDP, Pipeline |
| Qwen3-235B-A22B | MoE | FSDP, HSDP, Pipeline |
| BharatGen Param-1 2.9B | dense, remote code | DDP, FSDP |
| BharatGen Param-1 7B, Param2-17B | MoE, remote code | DDP, FSDP |
| Sarvam-1 2B | dense | DDP |
| Sarvam-M 24B | dense | FSDP |
| Sarvam-30B | MoE, remote code | FSDP |
| Sarvam-105B | MoE, remote code | QLoRA |
| Qwen3-VL 2B, 8B, 32B, 30B-A3B | image, video | DDP, FSDP2, HSDP |
| Qwen2.5-Omni 3B, 7B | audio | DDP, FSDP2, HSDP |
| ViT Base/Large/Huge, DINOv2-giant | image classes | DDP, FSDP2, HSDP |

Multimodal models do not yet support Pipeline, QLoRA or sequence packing. See the [multimodal guide](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/multimodal/).

## Other clusters

```bash
cp slurm/clusters/example.yaml .bhaskera/cluster.yaml    # partitions, GPUs per node, memory, network
python -m bhaskera.launcher.cluster_profile show
```

Without a profile, `submit.sh` uses `$BHASKERA_PARTITION`. Everything a run creates (recipes, checkpoints, logs, MLflow
records) stays in your run folder, the folder holding `submit.sh`.

## Known limits

- DDP needs the whole model on each GPU: Qwen3-235B does not fit even with QLoRA.
- SGLang serves text only; serve multimodal models with Ray Serve or vLLM 0.11+.
- The code-test sandbox needs Linux user namespaces.

Common errors and fixes are in [Troubleshooting](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/troubleshooting/).

## Citation

```bibtex
@software{exaai2026,
  title  = {ExaAI: Fine-Tuning Language and Multimodal Models on Slurm GPU Clusters},
  author = {{C-DAC}},
  year   = {2026},
  url    = {https://github.com/kishoryd/Bhaskera},
  note   = {Version 1.0.0}
}
```

## License and credits

© 2026 C-DAC. All rights reserved. See [SECURITY.md](SECURITY.md) and [CONTRIBUTING.md](CONTRIBUTING.md).

ExaAI is built on [Bhaskera](https://github.com/dcll-iiitd/Bhaskera) (Apache 2.0) and uses PyTorch, Hugging Face
transformers and PEFT, Ray, MLflow, vLLM, SGLang and FlashAttention.
