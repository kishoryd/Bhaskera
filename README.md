<div align="center">

<img src="docs/logo/exaai-logo.svg" alt="ExaAI" width="340">

Fine-tune language and multimodal models on Slurm GPU clusters. Built on [Bhaskera](https://github.com/dcll-iiitd/Bhaskera).

[![Version](https://img.shields.io/badge/version-1.0.0-0f62fe?labelColor=161616)](CHANGELOG.md)
[![Python](https://img.shields.io/badge/python-3.11-0f62fe?labelColor=161616)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8-0f62fe?labelColor=161616)](#installation)
[![transformers](https://img.shields.io/badge/transformers-5.25-0f62fe?labelColor=161616)](#models)

[Quick start](#quick-start) · [Installation](#installation) · [Performance](#performance) · [Models](#models) ·
[User guide](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/) · [Changelog](CHANGELOG.md)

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
- FSDP loads checkpoints larger than host memory: Qwen3-235B-A22B (470 GB) on 187 GB nodes.
- Images, video and audio (Qwen3-VL, Qwen2.5-Omni) and image classification (ViT, DINOv2).
- A wrong `model.quantization` value is now an error instead of a silent bf16 run.

Details in the [changelog](CHANGELOG.md).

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

| Situation | What to do |
|---|---|
| ExaAI is installed on your cluster | `module load bhaskera` |
| Shared install, no `module` command | Export `BHASKERA_DIR`, `BHASKERA_KIT`, `BHASKERA_CLUSTER_PROFILE` and `PATH` ([how](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/installation/#option-a-without-modules)) |
| Slurm, but no shared install | Your own copy, below. No administrator needed |
| No Slurm | Your own copy, then [Without Slurm](#without-slurm) |
| One install for all users of a cluster | `slurm/install-bhaskera.sh`, see [Setting Up on Another Cluster](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/new-cluster/) |

Your own copy (Linux x86-64, NVIDIA driver for CUDA 12):

```bash
git clone https://github.com/kishoryd/Bhaskera.git && cd Bhaskera
BHASKERA_CUDA=12.8 bash setup.sh                       # BHASKERA_CUDA is needed only on a machine without a GPU
source .venv/bin/activate
uv pip install -r slurm/requirements-paramrudra.lock   # the versions every benchmark used
export BHASKERA_DIR=$PWD
```

This gives PyTorch 2.8 (CUDA 12.8), transformers 5.25 and a prebuilt flash-attention 2.8.3. Run `setup.sh` inside the
clone: it writes `bhaskera-activate.sh`, which every job sources.

### Without Slurm

Slurm only provides the nodes. On a single machine:

```bash
cp configs/text/ddp.yaml my.yaml          # set model.name and the data paths
bhaskera-tokenize --config my.yaml
bhaskera-train --config my.yaml           # all visible GPUs; --num-workers N for fewer
```

On several machines, join them with Ray first and give the total GPU count:

```bash
ray start --head --port=6379                      # machine 1
ray start --address=<machine-1>:6379              # each other machine
RAY_ADDRESS=<machine-1>:6379 bhaskera-train --config my.yaml --num-workers 16
```

Set `NCCL_SOCKET_IFNAME` to the fast network on every machine if there is more than one. Export, inference and
evaluation work the same way. `submit.sh`, restart after node faults and the dashboard's Jobs and Cluster pages need Slurm.

## Performance

LoRA at 4,096 tokens on PARAM Rudra (2 × A100 80 GB PCIe per node, InfiniBand). MFU per GPU for the fastest strategy of
each model; memory is the peak per GPU.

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

From 8 to 128 nodes these lose less than 2.5 points, because LoRA sends only adapter gradients over the network. Every
strategy, the multimodal runs and the method are on the [benchmarks page](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/benchmarks/).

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

Compute nodes usually have no internet, so models and data must be on disk first. A recipe can name them by Hugging Face
address (`model.name: Qwen/Qwen3-14B`, `data.train_path: hf://owner/dataset`) and `submit.sh` downloads them on a login
node.

Formats: JSONL, JSON, CSV, TSV, Parquet, Arrow and plain text. `data.format` is one of `chatml`, `alpaca`, `sharegpt`,
`prompt_completion`, `dolly`, `qa`, `scored_response`, `tool_calling` or `reasoning`. Tokenised data belongs to one
tokenizer; using it with another model family is refused before the job is queued.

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
| BharatGen Param-1 2.9B, Param-1 7B MoE, Param2-17B MoE | remote code | DDP, FSDP |
| Qwen3-VL 2B, 8B, 32B, 30B-A3B | image, video | DDP, FSDP2, HSDP |
| Qwen2.5-Omni 3B, 7B | audio | DDP, FSDP2, HSDP |
| ViT Base/Large/Huge, DINOv2-giant | image classes | DDP, FSDP2, HSDP |

Multimodal models do not yet support Pipeline, QLoRA or sequence packing. See [docs/multimodal](docs/multimodal/README.md).

## Other clusters

```bash
cp slurm/clusters/example.yaml .bhaskera/cluster.yaml    # partitions, GPUs per node, memory, network
python -m bhaskera.launcher.cluster_profile show
```

Without a profile, `submit.sh` uses `$BHASKERA_PARTITION`. Everything a run creates (recipes, checkpoints, logs, MLflow
records) stays in your run folder, the folder holding `submit.sh`.

## Known limits

- MoE models are slow under FSDP and HSDP. QLoRA saves little on them, because the stacked experts stay in bf16.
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
