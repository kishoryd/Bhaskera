#!/bin/bash
# Install SGLang for ExaAI's chat server (./submit.sh serve ... --engine sglang). Run it on a login node WITH internet, once.
#
#   bash install-sglang.sh [<install folder>]        default: $BHASKERA_HOME/sglang
#
# SGLang brings its own PyTorch, so it gets a separate Python environment; ExaAI's training environment is not touched.
# The chat server finds it at $BHASKERA_HOME/sglang (or BHASKERA_SGLANG_HOME / BHASKERA_SGLANG_PYTHON).
# SGLANG_VERSION picks the release (default: the newest pip offers). Like install-vllm.sh it keeps a copy of this node's C headers for the
# compute nodes, which have none and need gcc for the kernels SGLang compiles.
set -euo pipefail
DEST="${1:-${BHASKERA_SGLANG_HOME:-${BHASKERA_HOME:?load the module first (module load bhaskera/1.0.2) or give an install folder}/sglang}}"
PYTHON="${BHASKERA_PYTHON:-${BHASKERA_HOME:+$BHASKERA_HOME/venv/bin/python}}"
PYTHON="${PYTHON:-python3}"
if ! timeout 20 "$PYTHON" -c "import urllib.request as u; u.urlopen('https://pypi.org/simple/pip/', timeout=15)" 2>/dev/null; then
    echo "this node cannot reach the internet: run the script on a login node that can (see the cluster profile's download_hosts)"; exit 1
fi
SPEC="sglang[all]${SGLANG_VERSION:+==$SGLANG_VERSION}"
echo "creating $DEST with $SPEC (several GB; a few minutes) ..."
"$PYTHON" -m venv "$DEST"
"$DEST/bin/pip" install --upgrade pip --quiet
"$DEST/bin/pip" install --no-cache-dir "$SPEC"
if [[ -f /usr/include/stdlib.h ]]; then
    rm -rf "$DEST/c-include" && cp -rL /usr/include "$DEST/c-include" 2>/dev/null || true
    echo "C headers copied to $DEST/c-include (used when a compute node has none)"
fi
"$DEST/bin/python" -c "import sglang, torch; print('sglang', sglang.__version__, 'torch', torch.__version__)"
echo "done: ./submit.sh serve --run <run id> --engine sglang"
