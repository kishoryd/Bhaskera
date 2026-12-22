#!/bin/bash
# Install SGLang in its own environment, for ./submit.sh serve --engine sglang (login node with internet).
#
#     bash install-sglang.sh [<install folder>]        # default: $BHASKERA_HOME/sglang
set -euo pipefail
DEST="${1:-${BHASKERA_SGLANG_HOME:-${BHASKERA_HOME:?load the module first (module load bhaskera/1.0.0) or give an install folder}/sglang}}"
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
