<div align="center">

<img src="docs/logo/exaai-logo.svg" alt="ExaAI" width="340">

Fine-tune language and multimodal models on Slurm GPU clusters. Built on [Bhaskera](https://github.com/dcll-iiitd/Bhaskera).

[![Version](https://img.shields.io/badge/version-1.0.0-0f62fe?labelColor=161616)](https://github.com/CDACIndia/ExaAI/releases/latest)
[![Python](https://img.shields.io/badge/python-3.11-0f62fe?labelColor=161616)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8-0f62fe?labelColor=161616)](#installation)
[![transformers](https://img.shields.io/badge/transformers-5.25-0f62fe?labelColor=161616)](#models)

[Quick start](#quick-start) · [Installation](#installation) · [Performance](#performance) · [Models](#models) · [Documentation](#documentation) ·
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

## How it works

```mermaid
flowchart LR
    M[Model] --> T[Tokenise<br/>once, CPU]
    D[Data] --> T
    T --> R[Recipe<br/>YAML]
    R --> P[Preflight<br/>checks]
    P --> S[Train<br/>Slurm + Ray, GPUs]
    S --> E[Evaluate]
    E --> U[Register · Chat · Export]
```

| Stage | Command |
|---|---|
| Get a model and data | `python -m bhaskera.downloads get` |
| Tokenise | `./submit.sh tokenize <recipe>` |
| Train | `./submit.sh <recipe> <nodes> <hours>` |
| Watch | `bhaskera-dashboard ray` |
| Continue after a stop | `./submit.sh resume --run <id>` |
| Measure | `./submit.sh eval --run <id> --tasks <list>` |
| Keep and use | `register add`, `./submit.sh serve`, `export merge` |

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
| ExaAI is installed on your cluster | [Load the module](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/installation/#option-a-module) |
| A shared install, but no `module` command | [Use the shared install without modules](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/installation/#option-a-without-modules) |
| Slurm, but no shared install (no administrator needed) | [Install your own copy](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/installation/#option-b-own-install) |
| No Slurm: one GPU machine or several | [Run without Slurm](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/installation/#option-c-no-slurm) |
| You run a cluster and want one install for all users | [Set up a shared install](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/new-cluster/) |

Your own copy, in short (Linux x86-64, NVIDIA driver for CUDA 12):

```bash
git clone https://github.com/CDACIndia/ExaAI.git && cd ExaAI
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

Indian models on 8 and 128 nodes (16 and 256 GPUs): LoRA at 4,096 tokens, 1 row per GPU and 8 accumulation steps
(Sarvam-105B: QLoRA at 2,048 tokens). DDP keeps its speed per GPU at 128 nodes. FSDP moves the model's weights over the
network, so Param2 and Sarvam-30B gain little beyond 8 nodes. Memory is the highest use of one GPU.
More in [Benchmarks](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/benchmarks/).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/chart-indic-scale-dark.svg">
  <img alt="MFU and tokens per second on 8 and 128 nodes for Sarvam-1, Sarvam-M, Param2-17B, Sarvam-30B and Sarvam-105B" src="docs/assets/chart-indic-scale-light.svg" width="100%">
</picture>

| Model | Strategy | Tokens/s, 8 nodes | Tokens/s, 128 nodes | MFU, 8 nodes | MFU, 128 nodes | Memory |
|---|---|---:|---:|---:|---:|---:|
| Sarvam-1 2B | DDP | 101,000 | 1,562,000 | 23.6% | 22.3% | 7 GiB |
| Sarvam-M 24B | FSDP | 3,850 | 49,800 | 7.7% | 6.2% | 13 GiB |
| Param2-17B-A2.4B (MoE) | FSDP | 5,050 | 13,400 | 1.1% | 0.2% | 24 GiB |
| Sarvam-30B (MoE) | FSDP | 4,870 | 15,100 | 2.0% | 0.4% | 42 GiB |
| Sarvam-105B (MoE) | QLoRA + DDP | 4,310 | 58,600 | 5.9% | 5.6% | 68 GiB |

Serving with vLLM 0.35, on one node unless the table says otherwise: tokens per second for everybody together, when 1 to 256
people ask short questions at the same moment through API keys. Each copy of a model works on 128 answers at a time; more
people wait in line. The last column is the usual wait for the first word. Every question was answered.

| Model | GPUs | 1 person | 32 people | 128 people | 256 people | First word, 256 people |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-VL-2B | 1 | 258 | 6,230 | 14,400 | 14,300 | 1.9 s |
| Qwen2.5-Omni-3B | 1 | 149 | 3,080 | 7,140 | 8,260 | 0.9 s |
| Qwen3-14B | 2, one copy on each | 52 | 1,400 | 4,320 | 6,490 | 0.2 s |
| Qwen3-VL-8B | 1 | 89 | 2,400 | 6,350 | 6,110 | 4.0 s |
| Param2-17B-A2.4B (MoE) | 2, split over both | 167 | 1,580 | 5,240 | 5,170 | 5.2 s |
| Sarvam-30B (MoE) | 2, one copy on each | 21 | 607 | 2,350 | 4,580 | 0.3 s |
| Qwen3-30B-A3B (MoE) | 2, split over both | 151 | 1,720 | 3,740 | 3,800 | 5.0 s |
| Nemotron-Cascade-3-30B-A3B (MoE) | 2, split over both | 214 | 1,830 | 3,720 | 3,740 | 6.2 s |
| Muse-Glimmer-1.5-30B | 2, split over both | 45 | 992 | 1,870 | 1,870 | 15.5 s |
| Gemma-4-31B | 2, split over both | 41 | 860 | 1,760 | 1,740 | 13.9 s |
| Qwen3.8-27B | 2, split over both | 47 | 908 | 1,630 | 1,610 | 15.8 s |
| Qwen2.5-72B | 4 on 2 nodes, split | 20 | 418 | 1,100 | 1,110 | 21.8 s |

Options that change the speed, measured on one node straight against the server, with short writing tasks and with
editing tasks whose answers repeat much of the question:

- **Two copies or one split copy.** Two copies serve more people (Qwen3-14B: 4,470 tokens/s for 128 people, 3,550
  split); one copy split over both GPUs answers one person faster (85 tokens/s, against 52).
- **8-bit weights** (`--fp8`) halve the GPUs a model needs at about the same speed. Qwen3-30B-A3B on one GPU gives 4,700
  tokens/s for 128 people (3,910 split over two), and Qwen2.5-72B fits on the two GPUs of one node (950, against 1,100
  on four GPUs over two nodes).
- **Speculative decoding from the prompt** (`--speculative ngram`) is 3 to 4 times faster for one person when the answer
  repeats the question, as in editing (Qwen3-14B: 188 tokens/s, against 51), and about 3 times slower for free writing
  with many people (1,190 against 3,780 for 128). Use it for editing and summarising with few people.
- **MTP** (`--speculative mtp`), for models trained with a draft layer such as Qwen3.8-27B, about doubles the speed for
  one person (86 tokens/s, against 47) and costs a little with 128 people (1,460 against 1,630).

## Choosing a parallelism

| Strategy | When |
|---|---|
| QLoRA + DDP | Dense models up to about 123B. Fastest at every node count |
| DDP | The model fits on one GPU. Also the best choice for Qwen3-30B-A3B |
| Pipeline | Very large models. Fastest for Qwen3-235B-A22B |
| FSDP2 / HSDP | Only when nothing else fits. Weights cross the network every step |

`./submit.sh recommend <model>` picks one for your GPU. Under DDP, `training.distributed.expert_parallel: N` spreads MoE
experts over N GPUs (Qwen3-30B-A3B: 34.6 GB instead of 61.6 GB per GPU, twice as fast). Context parallelism splits
very long sequences over GPUs with every method but Pipeline, for dense and MoE text models; it is still behind `BHASKERA_EXPERIMENTAL=1`. More in [Choose a parallelism](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/parallelism/) and
[Scale training](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/scaling/).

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

To train on several datasets at once, list their folders with a weight each under `data.mix`
([how](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/data/#train-on-several-datasets)).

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

Other column names are mapped with `data.format_options` (for example `messages_field: conversation`); see [Prepare data](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/data/).

Files can be JSONL, JSON, CSV, TSV, Parquet, Arrow or plain text. Hugging Face names are downloaded by `submit.sh`
before the job starts. Check, clean and split files before tokenising:

```bash
bhaskera-data inspect raw.jsonl --format chatml --seq-len 4096
bhaskera-data clean   raw.jsonl clean.jsonl --format chatml --mask-pii --max-tokens 4096
bhaskera-data split   clean.jsonl --val-fraction 0.02 --test-fraction 0.02
```

### Data versions

Register a data folder or file under a name, and ExaAI records a version number and a fingerprint of its content. Every
training run on registered data is tagged with that version, so you can always tell which data made a model.

```bash
python -m bhaskera.dataversions add --name support --path data/train.jsonl --note "first cut"
python -m bhaskera.dataversions list
python -m bhaskera.dataversions verify support:1
```

More in [Downloads and versions](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/downloads/).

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

Every command, option, recipe setting and environment variable is in the [Command reference](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/cli/).

## Evaluate, register, serve

```bash
./submit.sh eval  --run <id> --tasks arc_easy,hellaswag --limit 200     # tuned vs base
./submit.sh judge --run <id> --judge-model <folder> --mode pairwise     # or rubric, code
python -m bhaskera.launcher.register add --run <id> --name my-assistant --alias champion
./submit.sh serve --run my-assistant@champion --engine vllm             # ray (default), vllm, auto
./submit.sh tool export merge --run my-assistant@champion --out exports/my-assistant
```

A registered name (`my-assistant`, `my-assistant:2`, `my-assistant@champion`) works wherever a run id does. More in
[Evaluate, export and serve](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/export-and-serve/) and [Model registry](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/registry/).

## Recovery

- `./submit.sh resume --run <id>` continues from the last checkpoint; `--step N` rolls back to an earlier one.
- A worker that dies on a healthy node is restarted inside the job from the newest checkpoint.
- A job stopped by a faulty node requeues itself without that node and resumes, at most twice
  (`BHASKERA_AUTO_RESTART=0` turns it off). More in [Resume a run](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/resume/).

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

Without a profile, `submit.sh` uses `$BHASKERA_PARTITION`. Administrators: [Set up another cluster](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/new-cluster/). Everything a run creates (recipes, checkpoints, logs, MLflow
records) stays in your run folder, the folder holding `submit.sh`.

## Known limits

- Serve multimodal models with Ray Serve or vLLM 0.11+.

Common errors and fixes are in [Troubleshooting](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/troubleshooting/).

## Documentation

| Section | Pages |
|---|---|
| Get started | [Introduction to fine-tuning](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/fine-tuning-basics/) · [Introduction to HPC](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/hpc-basics/) · [Installation](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/installation/) · [Quickstart](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/start-here/) · [Tutorial](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/workflow/) |
| Guides | [Prepare data](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/data/) · [Downloads and versions](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/downloads/) · [Recipes](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/recipes/) · [Choose a parallelism](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/parallelism/) · [Scale training](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/scaling/) · [Multimodal](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/multimodal/) · [Monitor a run](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/monitoring/) · [Resume a run](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/resume/) · [Model registry](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/registry/) · [Evaluate, export and serve](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/export-and-serve/) · [Dashboard](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/homepage/) · [Advanced usage](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/advanced/) |
| Reference | [Command reference](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/cli/) · [Glossary](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/glossary/) · [Benchmarks](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/benchmarks/) · [Why ExaAI](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/why/) |
| Administration | [Set up another cluster](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/new-cluster/) |
| Development | [Architecture](docs/architecture.md) · [Decision notes](docs/decisions/README.md) · [Contributing](CONTRIBUTING.md) |
| Help | [Troubleshooting](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/troubleshooting/) |

## Citation

```bibtex
@software{exaai2026,
  title  = {ExaAI: Fine-Tuning Language and Multimodal Models on Slurm GPU Clusters},
  author = {{C-DAC}},
  year   = {2026},
  url    = {https://github.com/CDACIndia/ExaAI},
  note   = {Version 1.0.0}
}
```

## License and credits

© 2026 C-DAC. Licensed under the [Apache License 2.0](LICENSE); see [NOTICE](NOTICE) for credits. See also [SECURITY.md](SECURITY.md) and [CONTRIBUTING.md](CONTRIBUTING.md).

ExaAI is built on [Bhaskera](https://github.com/dcll-iiitd/Bhaskera) (Apache 2.0) and uses PyTorch, Hugging Face
transformers and PEFT, Ray, MLflow, vLLM and FlashAttention.
