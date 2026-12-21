#!/bin/bash
# Install ExaAI centrally for all PARAM Rudra users (run once, by the maintainer, on a login node).
#
#   bash install-bhaskera.sh                      # installs to /home/apps/bhaskera/1.0.0
#   WITH_ENGINES=1 bash install-bhaskera.sh       # also installs vLLM and SGLang (separate environments, a few GB each)
#   PREFIX=/some/other/path bash install-bhaskera.sh
#
# Layout created under $PREFIX:
#   src/        ExaAI source (git clone, pinned to $REF)
#   python/     the Python 3.11 interpreter the environment uses (must be readable by everyone)
#   venv/       Python 3.11 environment: torch 2.8.0+cu128, flash-attn 2.8.3 (prebuilt), transformers 5.25, bitsandbytes
#   observability/  Prometheus and Grafana (charts in the Ray Dashboard; skip with WITH_CHARTS=0)
#   share/kit/  train.sbatch, tokenize.sbatch, submit.sh, make-quickstart.py, install-vllm.sh, recipes/, configs/  (users copy this to /scratch)
# Then install the modulefile:  bhaskera/1.0.0.lua  ->  <a MODULEPATH dir>/bhaskera/1.0.0.lua
#
# The environment is built at its final path on purpose: Python environments cannot be moved.
set -euo pipefail
PREFIX="${PREFIX:-/home/apps/bhaskera/1.0.0}"
REPO="${REPO:-https://github.com/kishoryd/Bhaskera.git}"
REF="${REF:-main}"                           # what to install: main, a branch, or a tag. (The tag v1.0.0 is the first build of 2026-11-23 and is not moved.)
KIT="$(cd "$(dirname "$0")" && pwd)"         # folder holding train.sbatch, submit.sh, recipes/
FA_WHEEL="https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post2/flash_attn-2.8.3.post2+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl"

echo "== ExaAI -> $PREFIX (repo $REPO @ $REF)"
mkdir -p "$PREFIX"
[[ -d "$PREFIX/src/.git" ]] || git clone -q "$REPO" "$PREFIX/src"
git -C "$PREFIX/src" fetch -q origin && git -C "$PREFIX/src" checkout -q "$REF"

# Keep the Python interpreter inside $PREFIX. By default uv puts it in the installing user's home folder, and the
# environment would only be a link to it, which other users cannot read.
export UV_PYTHON_INSTALL_DIR="$PREFIX/python"

# Login nodes have no GPU, so CUDA must be named explicitly or setup.sh installs a CPU-only torch.
cd "$PREFIX/src"
BHASKERA_CUDA=12.8 BHASKERA_VENV="$PREFIX/venv" bash setup.sh

source "$PREFIX/venv/bin/activate"
uv pip install "$FA_WHEEL"                   # prebuilt: no nvcc needed (there is no CUDA 12 toolkit module)
# Exact versions of the environment used for every benchmark run. Newer Ray / grpcio releases break
# multi-node start-up on PARAM Rudra (InvalidAuthToken, or workers timing out waiting for the head node).
uv pip install -r "$KIT/requirements-paramrudra.lock"

mkdir -p "$PREFIX/share/kit/recipes"
cp "$KIT"/train.sbatch "$KIT"/eval.sbatch "$KIT"/serve.sbatch "$KIT"/tokenize.sbatch "$KIT"/judge.sbatch "$KIT"/tool.sbatch "$KIT"/submit.sh "$KIT"/make-quickstart.py "$KIT"/install-vllm.sh "$KIT"/install-sglang.sh "$PREFIX/share/kit/"
cp "$KIT"/recipes/*.yaml "$PREFIX/share/kit/recipes/"
rm -rf "$PREFIX/share/kit/configs" && cp -r "$PREFIX/src/configs" "$PREFIX/share/kit/configs"      # the text and multimodal starters (configs/multimodal/ddp.yaml ...)
mkdir -p "$PREFIX/share/kit/clusters" && cp "$KIT"/clusters/*.yaml "$PREFIX/share/kit/clusters/"      # cluster profiles
chmod +x "$PREFIX/share/kit/submit.sh"
bash "$KIT/install-c-headers.sh" "$PREFIX"       # C headers for Triton on compute nodes that have none (see scripts/job_env.sh)

# Video and audio decoding for multimodal fine-tuning (images need nothing extra), under the same pins.
uv pip install av soundfile -c "$KIT/requirements-paramrudra.lock"

# EleutherAI lm-evaluation-harness, to benchmark a tuned model against its base (needs internet; skip with WITH_EVAL=0).
# Installed under the benchmark pins, so it cannot change torch, transformers or the other tested versions.
if [[ "${WITH_EVAL:-1}" == "1" ]]; then
    uv pip install "lm-eval[api]>=0.4.5" -c "$KIT/requirements-paramrudra.lock"
fi

# Prometheus and Grafana for the time-series charts of the Ray Dashboard (needs internet; skip with WITH_CHARTS=0).
# Without them the dashboard still lists every node and GPU, only the charts are missing.
if [[ "${WITH_CHARTS:-1}" == "1" ]]; then
    bash "$KIT/install-observability.sh" "$PREFIX/observability"
fi

# vLLM and SGLang are optional chat engines. They live in their own environments next to venv/ ($PREFIX/vllm, $PREFIX/sglang),
# because they need other versions of torch and transformers than training does. Without them, chat uses Ray Serve.
if [[ "${WITH_ENGINES:-0}" == "1" ]]; then
    BHASKERA_HOME="$PREFIX" bash "$KIT/install-vllm.sh"
    BHASKERA_HOME="$PREFIX" bash "$KIT/install-sglang.sh"
fi

chmod -R a+rX "$PREFIX"

python - <<'EOF'
import torch, flash_attn, bitsandbytes, bhaskera, transformers, ray, peft
print(f"OK  torch {torch.__version__} (CUDA {torch.version.cuda})  flash-attn {flash_attn.__version__}  "
      f"bitsandbytes {bitsandbytes.__version__}  transformers {transformers.__version__}  ray {ray.__version__}  peft {peft.__version__}")
EOF
echo "== done. Modulefile: set 'root' to $PREFIX in bhaskera/1.0.0.lua and place it in a MODULEPATH directory."
