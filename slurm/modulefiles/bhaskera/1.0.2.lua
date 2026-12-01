-- Lmod modulefile: ExaAI 1.0.2 (distributed LoRA / QLoRA fine-tuning of LLMs) on PARAM Rudra.
-- Install with install-bhaskera.sh, then copy this file to <MODULEPATH dir>/bhaskera/1.0.2.lua
local root = "/home/apps/bhaskera/1.0.2"
local quickstart = "/home/apps/bhaskera/quickstart"   -- shared models, tokenised data and ready recipes (see make-quickstart.py)

whatis("Name: ExaAI")
whatis("Version: 1.0.2")
whatis("Description: Ray-native distributed LoRA/QLoRA fine-tuning of LLMs (DDP, QLoRA, Pipeline, FSDP, HSDP) on A100 GPU nodes")
whatis("URL: https://github.com/kishoryd/Bhaskera")

family("condaenv")                                -- same family as AIStack Python envs: one at a time

setenv("BHASKERA_HOME", root)
setenv("BHASKERA_DIR",  pathJoin(root, "src"))    -- used by train.sbatch / tokenize.sbatch / submit.sh
setenv("BHASKERA_KIT",  pathJoin(root, "share/kit"))
setenv("BHASKERA_OBSERVABILITY", pathJoin(root, "observability"))   -- Prometheus and Grafana for the Ray Dashboard charts
setenv("BHASKERA_CLUSTER_PROFILE", pathJoin(root, "share/kit/clusters/param-rudra.yaml"))   -- partitions, GPUs per node and network interface of this cluster
setenv("BHASKERA_QUICKSTART", quickstart)
setenv("VIRTUAL_ENV",   pathJoin(root, "venv"))
prepend_path("PATH",    pathJoin(root, "venv/bin"))
setenv("MLFLOW_ALLOW_FILE_STORE", "true")
setenv("BHASKERA_MODULE", myModuleFullName())     -- bhaskera-dashboard prints "module load <this>" for laptops
-- how users log in from a laptop; bhaskera-dashboard prints its tunnel commands with these
setenv("BHASKERA_LOGIN_HOST", "paramrudra.cdacb.in")
setenv("BHASKERA_LOGIN_PORT", "4422")

help([[
ExaAI 1.0.2 -- distributed LoRA / QLoRA fine-tuning of large language models
on PARAM Rudra GPU nodes (2 x A100 80 GB per node), 1 to 128+ nodes.

  Includes: torch 2.6.0+cu124, flash-attn 2.7.3, bitsandbytes, transformers 4.57, ray, peft.

  New in 1.0.2: ExaAI finds your Slurm account for you (set SLURM_ACCOUNT to choose another), the dashboard ports are
  yours and never clash with other users, and the tunnel command lands on a login node with internet.

  New in 1.0.1: chat on Ray Serve, vLLM or SGLang (./submit.sh serve ... --engine auto picks one), automatic restart
  after a node fault, expert parallelism for MoE models, export of a merged Hugging Face model, data cleaning, and
  judging a model with a stronger one. The dashboard has a Tools tab for these. vLLM and SGLang are installed only
  if the maintainer asked for them; without them the chat uses Ray Serve.

Quick start (models, tokenised data and ready recipes are on shared storage; nothing to download):

  module load bhaskera/1.0.2
  mkdir -p ~/bhaskera-runs && cp -r $BHASKERA_KIT/. ~/bhaskera-runs/        # any folder you choose; the dashboard makes ~/bhaskera-runs for you if you skip this
  cd ~/bhaskera-runs
  cp $BHASKERA_QUICKSTART/recipes/*.yaml recipes/
  ./submit.sh recipes/qwen3-14b-qlora.yaml 8 1        # recipe, nodes, hours

User manual: https://kishoryd.github.io/ParamRudra-20PF-UserManual/bhaskera/
]])
