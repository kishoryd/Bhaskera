<p align="left"><img src="docs/logo/exaai-logo.svg" alt="ExaAI, powered by Bhaskera" width="330"></p>

# ExaAI

*Powered by Bhaskera.*

ExaAI fine-tunes large language models on Slurm GPU clusters. You describe a run in one YAML file (the model, the data,
how to spread it over the GPUs) and submit it. ExaAI starts Ray on the nodes your job gets, trains LoRA adapters,
checkpoints, and logs the results. It also handles models that read images, video and audio.

It started on PARAM Rudra (2 × A100 80 GB per node) and has been run there on 8 to 128 nodes with models from 14B to 235B
parameters. Nothing in the code is specific to that machine: partitions, GPUs per node and the network interface come from a
small [cluster profile](#other-clusters), so it should run on yours.

Version 1.0.0. Python 3.11, PyTorch 2.6, transformers 4.57. The full guide is at
<https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/>; this page is the short version. **Every command, flag, recipe setting and environment variable** is listed in the
[Command Reference](docs/cli.md).

![ExaAI architecture](docs/architecture.svg)

## Try it

On PARAM Rudra the module has everything:

```bash
module load bhaskera                 # the shared install; its full name is bhaskera/1.0.0
mkdir -p ~/bhaskera-runs && cp -r $BHASKERA_KIT/. ~/bhaskera-runs/ && cd ~/bhaskera-runs        # or any folder you choose; the dashboard makes ~/bhaskera-runs for you if you skip this

./submit.sh recipes/qwen3-14b-qlora-ddp.yaml 8 1     # recipe, nodes, hours
```

`submit.sh` checks the recipe on the login node first (model files, libraries, data, whether it fits in GPU memory), picks the
partition, and submits. A first job runs only 10 steps, so you see whether everything works in a few minutes.

To install your own copy, see [Install](#install) below.

## Command reference

ExaAI is used from the terminal; the dashboard runs the same commands. [docs/cli.md](docs/cli.md) lists every option of each:

| Command | What it does |
|---|---|
| `./submit.sh <recipe> <nodes> [hours]` and its modes `tokenize`, `resume`, `serve`, `eval`, `judge`, `tool`, `recommend` | Submit any job with the right partition and time limit |
| `bhaskera-tokenize` | Turn raw data into the tokenised cache a recipe trains on |
| `bhaskera-data inspect\|clean\|convert\|dedupe\|filter\|split` | Check, clean, convert and mask personal data in data files |
| `bhaskera-preflight` | Check a recipe before it is queued |
| `bhaskera-train` | The training job's Ray program (run inside the Slurm job) |
| `bhaskera-evaluate run\|prepare\|init-task\|review\|show\|where\|media` | Benchmark a tuned model against its base (text, pictures, video, audio) |
| `bhaskera-sweep plan\|submit\|report` | Try several values of a few options and rank the runs |
| `bhaskera-dashboard ray\|start\|stop\|status\|tunnel\|ssh-config\|portal` | The ExaAI page, MLflow and the laptop tunnel |
| `bhaskera-nodes list\|exclude\|forget`, `bhaskera-diag`, `bhaskera-diagnose` | Faulty nodes, and what a failed job left behind |
| `bhaskera-infer` | Generate text with a model and adapter on one GPU |
| `python -m bhaskera.launcher.register add\|list\|resolve\|show` | Keep a trained model under a name, version and alias |
| `python -m bhaskera.launcher.export merge\|adapter\|full` | Write a merged Hugging Face folder |
| `python -m bhaskera.launcher.serve ...`, `serve_pick`, `recommend` | Chat servers (Ray Serve, vLLM, SGLang) and advice on a setup |
| `python -m bhaskera.launcher.judge run`, `codetests run` | A stronger model judges the answers; code tests in a sandbox |
| `python -m bhaskera.launcher.resume show\|plan`, `autorestart`, `nodecheck`, `fetch`, `python -m bhaskera.downloads` | Resume, restart after a node fault, node checks, downloads |

The same page has the [recipe settings](docs/cli.md#recipe-settings) (all 162, with type, default and meaning) and the
[environment variables](docs/cli.md#environment-variables).

## Your own model and data

Compute nodes have no internet, so the model and data must be on disk first. Name them by their Hugging Face address in a recipe
(`model.name: Qwen/Qwen3-14B`, `data.train_path: hf://owner/dataset`) and `./submit.sh` downloads them on a machine that has internet,
or fetch them yourself with `python -m bhaskera.downloads get`. Your own data can be JSONL, JSON, CSV, TSV, Parquet, Arrow or plain
text (`.txt`), and `data.format` says what the columns mean: `chatml`, `alpaca`, `sharegpt`, `prompt_completion`, `dolly`, `qa`,
`scored_response`, `tool_calling` or `reasoning`. Tokenise once, then train:

```bash
./submit.sh tokenize recipes/tokenize-chatml.yaml    # prints two cache paths: put them in your recipe
./submit.sh recipes/qwen3-14b-qlora-ddp.yaml 8 12
```

Before tokenising, `python -m bhaskera.launcher.data_tools inspect|dedupe|filter|split` finds duplicates, empty answers and
rows that are too long.

Prepared data belongs to the tokenizer it was made with. Data made for one model family cannot train another (its token ids mean
other words, and ids past the model's vocabulary crash the GPU on the first step), so creating the recipe, *Check first* and the
start of training all refuse it and say which model the data was made for. Models of one family share a tokenizer, so data made
for Qwen3-14B trains Qwen3-30B-A3B as well.

## Recipes and starter configs

`slurm/recipes/` has 24 recipes: the five benchmarked models (Qwen3-14B, Qwen3-30B-A3B, Llama 3.3 70B, Mistral Large 123B, Qwen3-235B-A22B) with every method that fits them (QLoRA, LoRA + DDP, Pipeline, HSDP, FSDP2), plus the BharatGen Param models and a tokenise recipe, each with
its measured speed in the header. For a model that is not there, copy a starter from `configs/`: DDP, FSDP2, HSDP and pipeline for text models, and image, video
and audio for multimodal ones, each with its tokenizer config. `configs/config.yaml` lists every option. A key
that does nothing, like a typo, is reported with the closest real name. Multimodal data can be chat messages, LLaVA-style conversations, captions, question/answer pairs, transcripts or OpenAI-style messages (`data.format`).

## Parallelism

Choose it per run in the YAML:

- **QLoRA + DDP**: dense models up to about 123B; the fastest option at every node count.
- **DDP**: models that fit on one GPU, around 14B.
- **Pipeline**: MoE models and very large dense models.
- **FSDP and HSDP**: when nothing else fits. The weights cross the network every step, so it is slower.

`./submit.sh recommend <model folder or name>` suggests the method, parallelism, nodes and recipe for a model from its size, the GPU memory and these benchmarks (`--tokens` and `--hours` add a time estimate).
Two extra options work with DDP:

- `training.distributed.expert_parallel: N` shares the experts of a mixture-of-experts model over groups of N GPUs. On Qwen3-30B-A3B (one node, two A100s) it used 34.6 GB per GPU instead of 61.6 GB, ran a training step about twice as fast, and reached the same loss.
- `training.distributed.context_parallel: N` cuts a very long sequence over N GPUs. It saves memory (on Qwen3-14B with 8,192-token sequences: 41 GB per GPU instead of 55 GB) but it is slower, so use it only for sequences that do not fit otherwise. It is still marked experimental: set `BHASKERA_EXPERIMENTAL=1` to turn it on.

The preflight check refuses combinations that cannot work (for example expert parallelism with QLoRA) on the login node, before your job waits in the queue.

With LoRA only the small adapter gradients travel between nodes, so DDP, QLoRA and Pipeline scale almost linearly. Qwen3-14B
with QLoRA trains one epoch of 1.24B tokens in 49 minutes on 128 nodes at 34% MFU. More numbers are in the docs.

## Images, video and audio

Qwen3-VL (image, video) and Qwen2.5-Omni (audio) train with DDP, FSDP2 or HSDP, and the same recipes and Slurm setup. Media
files stay on disk and are decoded while training. Pipeline, QLoRA and packing are not available for these models yet.
See `docs/multimodal/README.md`.

## Where your files go

Everything you create stays in the folder you set up, the one that holds `submit.sh` (your *run folder*): `recipes/`, `checkpoints/`, `cache/` (prepared data), `logs/`,
`tasks/` (your own tests), benchmark results, `mlflow-runs/` (every run, its adapter, and the model registry), `.bhaskera/` (small settings) and `.cache/huggingface/`
(benchmark data). Nothing is written to the shared install. If you name no run folder, `~/bhaskera-runs` is made from the shared kit. If you already keep `~/mlflow-runs`, `~/.bhaskera` or `~/.cache/huggingface`, ExaAI keeps
using them until a copy or a link of the same name exists in the run folder (`ln -s ~/mlflow-runs mlflow-runs` brings them in with nothing moved). `MLFLOW_TRACKING_URI` overrides the MLflow place.
Shared models and prepared data (`BHASKERA_MODELS`, `BHASKERA_DATA`) are read-only copies kept by the administrators. Each folder is sorted into `text/` and `multimodal/`; the dashboard looks inside both, and a plain folder of models works too.

## The dashboard

```bash
bhaskera-dashboard ray
```

prints one SSH command for your laptop. Open <http://localhost:8265>. The menus at the top are **Train**, **Serve**, **Evaluate**, **Registry**, **Monitor** and **Docs**, and everything below is also available from the terminal.

The command always takes you to a login node that has internet (the page needs it to download models), and the ports it uses are your own. The command names the port the page listens on (`--hub-port`), so a command you typed earlier keeps working: an old dashboard of yours that still holds the port is stopped, and if another program holds it the dashboard says so and prints the command that fits. The page answers within seconds of starting; MLflow starts in the background and its link appears when it is ready. If you start the dashboard on a node without internet, it moves you to one that has it (`--stay` stops that).

- **Jobs and runs:** live loss, MFU, GPU load and the **GPU energy** a run used, a labelled progress bar and time-limit bar, the logs, and links to MLflow and the Ray Dashboard. A job can be cancelled, and a chat server closed, with two clicks. Jobs of yours that ExaAI did not start are shown as such, with their logs only.
- **Train:** *Create recipe* from a few choices (text or multimodal; QLoRA, DDP, FSDP2, HSDP, Pipeline, or your own YAML with every setting reachable). *Suggest a setup for this model* fills in the method from the measured benchmarks, and right after choosing what to train you can name the **adapter** (or the trained model): that name is its checkpoint folder and its run in MLflow (the recipe name when left empty). Then train, resume or cancel. *Prepare my data* and *Clean a data file* are under the data part. *Check first* runs every check and submits nothing. The help for each field is behind the small **i** beside its name.
- **Serve and Evaluate:** chat with a trained model (tuned, base, or side by side; pictures and audio can be attached), **benchmark** one or several models with the standard tests or your own, **judge** a model with a stronger one or run code tests, and **compare** them. Each run's **Actions** menu holds Chat, Benchmark, Merge model and Remove.
- **Registry:** saved models and data versions, with *Analyse* for each. Register a model under a name with a hand-off note (`name@alias` works wherever a run id does), or *Export* (merge) it as a normal Hugging Face folder as a small CPU job.
- **Downloads** (in Registry): models and datasets from Hugging Face into folders you choose, several at once, each with its own Cancel, with sign-in for private and gated repositories.
- **Data versions:** give a data folder a name, a number and a fingerprint, so every run records exactly what it trained on.

To test a model on your own questions, `python -m bhaskera.launcher.evaluate init-task` turns a question/answer JSONL file into a test, and `evaluate review` shows what tuning fixed, what it broke and what is still wrong.
If a job stops half way, `./submit.sh resume --run <run id>` (or **Resume**) continues from the last checkpoint; `--step N` goes back to an earlier one. A checkpoint is saved every 500 steps by default (`checkpoint.save_every_steps`).
Before each job every node is checked, and a failed job ends with a plain explanation of what went wrong and on which node. `BHASKERA_HUB_LAUNCH=0` turns starting jobs from the page off.

## Sweeps

`python -m bhaskera.launcher.sweep plan|submit|report sweep.yaml` runs one recipe with many values (grid or random), queues the
trials within your Slurm limits, and lists them best first. On the dashboard: **Train**, **Hyperparameter sweep**.

## After training

- `python -m bhaskera.launcher.export merge --run <run id> --out <folder>` (or `./submit.sh tool export merge --run <run id> --out <folder>` as a job) writes a standard Hugging Face model folder (the adapter merged into the base model, one weight file at a time); `export full` does the same for a full fine-tuning checkpoint.
- `./submit.sh serve --run <run id>` serves through Ray Serve (the default: one copy of the model per GPU, several answers at once, images, video and audio kept). `--engine vllm` or `--engine sglang` batch many users and long conversations (vLLM also serves pictures, video and audio; SGLang text only; install once with `install-vllm.sh` or `install-sglang.sh`), `--engine auto --context-len N` chooses from the model and the conversation length, and `--nodes N` serves across nodes (a model too big for one node needs vLLM or SGLang). `./submit.sh recommend <model> --serve` only advises.
- `./submit.sh judge --run <run id> --judge-model <folder> --mode pairwise|rubric|code` starts a stronger model as the judge next to yours, on one GPU node, and writes a report. In `pairwise` mode it compares your tuned answers with the base model's (both orders, with a position-bias check); `rubric` scores each answer from 1 to 10; `code` runs the programs your model writes against small tests, in a sandbox with no network and no access to your files. With 30 questions, differences smaller than about 10 points are noise: the base model judged against itself scores 48%, not 50%.
- A job that stops because of a node fault puts itself back in the queue, away from that node, and continues from its last checkpoint (at most twice; `BHASKERA_AUTO_RESTART=0` turns it off).
- `python -m bhaskera.launcher.data_tools clean|convert|inspect|split` works on every file type (JSONL, JSON, CSV, TSV, Parquet, Arrow, text, `.gz`): it repairs text, drops unusable and duplicate rows and can mask e-mail addresses, phone numbers, card numbers, IPs and keys.
- `python scripts/release.py check|prepare|bundle` checks a release is consistent (versions, CHANGELOG, clean tree, tag), cuts the CHANGELOG section, and builds the tarball with its checksum.

## Other clusters

Everything that belongs to one cluster is in a **cluster profile** (partitions and their time limits, GPUs and their memory, CPUs and host memory per node, network interface):

```bash
cp slurm/clusters/example.yaml .bhaskera/cluster.yaml          # in your run folder; then edit it
python -m bhaskera.launcher.cluster_profile show
```

Without one, `submit.sh` uses `$BHASKERA_PARTITION` and the hours you give. To install ExaAI for everyone on a new cluster, follow
[Setting Up on Another Cluster](https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/new-cluster/) in the guide.
It has been run end to end only on PARAM Rudra.

## Install

```bash
git clone https://github.com/kishoryd/Bhaskera.git && cd Bhaskera
BHASKERA_CUDA=12.4 bash setup.sh           # name the CUDA version: login nodes have no GPU
source .venv/bin/activate
uv pip install -r slurm/requirements-paramrudra.lock    # the package versions the benchmarks used
export BHASKERA_DIR=$PWD
```

For all users of a cluster, `slurm/install-bhaskera.sh` builds a shared install and `slurm/modulefiles/` has the Lmod modulefile; flash-attention and the other details are in the guide. On PARAM Rudra there is one shared version, `bhaskera/1.0.0`, and the maintainer keeps it up to date in place with `bash scripts/update_central.sh` (the latest code on `main`, or give a branch or tag): it checks that the code needs the same packages, keeps a backup with the commit to go back to, switches the code, job scripts and recipes, refreshes the modulefile, and checks that the module loads. The name users type never changes. A change that needs different packages means building the environment again: run `slurm/install-bhaskera.sh` with `PREFIX=<a new folder>` (`WITH_ENGINES=1` also installs vLLM and SGLang) and point the modulefile's `root` at it.

Adding a feature? [docs/new-feature-checklist.md](docs/new-feature-checklist.md) lists everything a feature has to reach (the install script, the dashboard, the release notes) and `test_integration.py` fails when something is missing.

## Security

The dashboard is private to your user, MLflow and the Ray Dashboard listen on the local machine only, and the Ray Dashboard is
read-only through the dashboard. [SECURITY.md](SECURITY.md) says what is protected and how to report a problem.

## Problems people hit on the first day

- **"Invalid account" or "account not found" when submitting.** ExaAI looks up your Slurm account (your login name if it is an account, otherwise your default one). If that is not the one you want, choose it: `export SLURM_ACCOUNT=<account>`. When Slurm refuses a job for its account, the message lists your accounts.
- **"channel 3: open failed: connect failed: Connection refused" in the tunnel window.** The browser asked before the page was listening, usually in the first seconds after a start: it stops by itself. If it goes on, the port in your command and the page's port differ: run `bhaskera-dashboard ray --info` and use the command it prints. `client_loop: send disconnect: Connection reset by peer` means the network dropped the SSH connection: run the same command again.
- **A training job crashes at the first step with "device-side assert triggered".** The data was prepared with another model's tokenizer. Recipes made now are refused before they reach the queue; for an older recipe, prepare the data again for its model.
- **The tunnel command looks different in `screen` or `tmux`.** A shell that never loaded the module does not know the cluster's login address. Run `module load bhaskera` in it, or give the address once (`bhaskera-dashboard --login-node <address>`); it is remembered.
- **`module load bhaskera/<version>` says the module is unknown.** The system's module cache is a little behind. Try once with `module --ignore_cache load bhaskera/<version>`.

## Known limits

- MoE models are slow outside Pipeline and expert parallelism. The BharatGen MoE models run under FSDP only.
- Context parallelism is experimental and slower than plain DDP; it is for sequences that do not fit otherwise.
- SGLang serves text only; a model that reads images, video or audio is served with Ray Serve or vLLM (0.11 or newer for Qwen3-VL).
- The code-test sandbox needs Linux user namespaces. Where a node does not allow them it falls back to a weaker, Python-level guard; `BHASKERA_CODETEST_ISOLATION=required` refuses to run code in that case.
- DDP needs the whole model on each GPU. Qwen3-235B does not fit with QLoRA.

## What you control, and what ExaAI handles

**Yours to edit:** the recipe or config for a run (`slurm/recipes/`, `configs/`), the cluster profile (`slurm/clusters/`), the
environment variables named in `src/bhaskera/launcher/README.md`, and your data. Each config key is described in the README of the
folder it belongs to: `data/`, `models/`, `distributed/`, `trainer/` and `utils/` under `src/bhaskera/`.

**Handled for you:** starting Ray on the nodes Slurm gives you, finding the layers LoRA and the parallel strategies need, sharding,
checkpoint writing and resuming, node checks, choosing the partition, and the dashboard. These are in `src/bhaskera/`, and you do not
need to touch them.

`scripts/` has a few tools: multimodal sample data, adapter export, and the MXFP4 converter. The history is in
[CHANGELOG.md](CHANGELOG.md).

---

© 2026 C-DAC. All rights reserved.
