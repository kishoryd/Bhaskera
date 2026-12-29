#!/bin/bash
# Install vLLM in its own environment, for ./submit.sh serve --engine vllm (login node with internet).
#
#     bash install-vllm.sh [<install folder>]        # default: $BHASKERA_HOME/vllm
set -euo pipefail
DEST="${1:-${BHASKERA_VLLM_HOME:-${BHASKERA_HOME:?load the module first (module load bhaskera/1.0.0) or give an install folder}/vllm}}"
VLLM_VERSION="${VLLM_VERSION:-0.36.0}"
FLASHINFER_VERSION="${FLASHINFER_VERSION:-0.7.6.post1}"     # the one this vLLM asks for
PYTHON="${BHASKERA_PYTHON:-${BHASKERA_HOME:+$BHASKERA_HOME/venv/bin/python}}"
PYTHON="${PYTHON:-python3}"
if ! timeout 20 "$PYTHON" -c "import urllib.request as u; u.urlopen('https://pypi.org/simple/pip/', timeout=15)" 2>/dev/null; then
    echo "this node cannot reach the internet: run the script on a login node that can (see the cluster profile's download_hosts)"; exit 1
fi
echo "creating $DEST with vLLM $VLLM_VERSION (several GB; a few minutes) ..."
"$PYTHON" -m venv "$DEST"
"$DEST/bin/pip" install --upgrade pip --quiet
"$DEST/bin/pip" install --no-cache-dir "vllm[audio]==$VLLM_VERSION" "ray[cgraph]" vllm-bnb-plugin "transformers>=5.26.0" tiktoken
# FlashInfer kernels built in advance: compute nodes without nvcc cannot build them (Qwen4 needs them)
"$DEST/bin/pip" install --no-cache-dir "flashinfer-jit-cache==$FLASHINFER_VERSION" --extra-index-url https://flashinfer.ai/whl/cu130
# Our vLLM plugins. param2: vLLM 0.36 runs Param2 through its transformers backend, which fails on Param2's own code,
# so this puts back vLLM 0.35's Param2 model. fastload: reads checkpoint files whole, several at once, which loads
# models about three times faster from a parallel file system than vLLM's memory-mapped reads.
for name in param2 fastload; do
    PLUGIN="$(dirname "$0")/vllm-plugins/$name"
    [[ -d "$PLUGIN" ]] || PLUGIN="${BHASKERA_HOME:-}/src/slurm/vllm-plugins/$name"
    if [[ -d "$PLUGIN" ]]; then
        "$DEST/bin/pip" install --no-cache-dir "$PLUGIN"
    else
        echo "warning: the $name plugin (slurm/vllm-plugins/$name) was not found (without param2, Param2 will not start; without fastload, models load slower)"
    fi
done
if [[ -f /usr/include/stdlib.h ]]; then
    rm -rf "$DEST/c-include" && cp -rL /usr/include "$DEST/c-include" 2>/dev/null || true
    echo "C headers copied to $DEST/c-include (used when a compute node has none)"
fi
"$DEST/bin/python" -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)"
echo "done: ./submit.sh serve --run <run id> --engine vllm"
