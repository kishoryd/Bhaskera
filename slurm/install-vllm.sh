#!/bin/bash
# Install vLLM for ExaAI's chat server (./submit.sh serve ... --engine vllm). Run it on a login node WITH internet, once.
#
#   bash install-vllm.sh [<install folder>]        default: $BHASKERA_HOME/vllm
#
# vLLM brings its own PyTorch, so it gets a separate Python environment; ExaAI's training environment is not touched.
# The chat server finds it by itself at $BHASKERA_HOME/vllm (or BHASKERA_VLLM_HOME / BHASKERA_VLLM_PYTHON).
# VLLM_VERSION picks the release. vLLM has its own PyTorch and transformers, so it does not have to match the training stack.
set -euo pipefail
DEST="${1:-${BHASKERA_VLLM_HOME:-${BHASKERA_HOME:?load the module first (module load bhaskera/1.0.0) or give an install folder}/vllm}}"
VLLM_VERSION="${VLLM_VERSION:-0.8.5.post1}"
PYTHON="${BHASKERA_PYTHON:-${BHASKERA_HOME:+$BHASKERA_HOME/venv/bin/python}}"
PYTHON="${PYTHON:-python3}"
if ! timeout 20 "$PYTHON" -c "import urllib.request as u; u.urlopen('https://pypi.org/simple/pip/', timeout=15)" 2>/dev/null; then
    echo "this node cannot reach the internet: run the script on a login node that can (see the cluster profile's download_hosts)"; exit 1
fi
echo "creating $DEST with vLLM $VLLM_VERSION (several GB; a few minutes) ..."
"$PYTHON" -m venv "$DEST"
"$DEST/bin/pip" install --upgrade pip --quiet
# vLLM 0.8.x needs transformers 4.x (transformers 5 removed an attribute its tokenizer cache uses)
"$DEST/bin/pip" install --no-cache-dir "vllm[audio]==$VLLM_VERSION" "transformers>=4.51.1,<4.58"
# vLLM compiles small Triton kernels with gcc, which needs the C headers; compute nodes of some clusters have none. Keep a copy of this node's.
if [[ -f /usr/include/stdlib.h ]]; then
    rm -rf "$DEST/c-include" && cp -rL /usr/include "$DEST/c-include" 2>/dev/null || true
    echo "C headers copied to $DEST/c-include (used when a compute node has none)"
fi
"$DEST/bin/python" -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)"
echo "done: ./submit.sh serve --run <run id> --engine vllm"
