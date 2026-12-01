#!/bin/bash
#
# Put a released version of ExaAI on the cluster for everybody.
#
#     bash scripts/deploy_central.sh 1.0.2
#
# Run it on a login node that has internet, as the account that owns /home/apps/bhaskera (the maintainer account). It:
#   1. downloads the release tag v<version> from GitHub,
#   2. builds /home/apps/bhaskera/<version> (Python environment, ExaAI, the job scripts, charts) with install-bhaskera.sh,
#   3. copies the modulefile to the module folder, WITHOUT changing which version is the default,
#   4. checks that the new module loads and imports.
#
# Older versions are not touched, so going back is just "module load bhaskera/<old version>".
# Add WITH_ENGINES=1 to also install vLLM and SGLang (a few GB, and they take a while).
#
set -euo pipefail

VERSION="${1:?usage: bash scripts/deploy_central.sh <version>   (for example 1.0.2)}"
APPS="${APPS:-/home/apps/bhaskera}"
MODULES="${MODULES:-/home/apps/AIStack/bhaskera}"
REPO="${REPO:-https://github.com/kishoryd/Bhaskera.git}"
BUILD="$APPS/build/rel-$VERSION"

if [[ -e "$APPS/$VERSION" ]]; then
    echo "$APPS/$VERSION already exists. Choose a new version number, or remove that folder first if you are sure."
    exit 1
fi

if ! curl -s -m 8 -o /dev/null -I https://github.com; then
    echo "This node cannot reach GitHub. Run this on a login node with internet (login01, login02, login03 or login05)."
    exit 1
fi

echo "== 1. Downloading v$VERSION"
mkdir -p "$APPS/build"
rm -rf "$BUILD"
git clone -q --branch "v$VERSION" --depth 1 "$REPO" "$BUILD"

echo "== 2. Building $APPS/$VERSION (this takes a while)"
PREFIX="$APPS/$VERSION" REF="v$VERSION" bash "$BUILD/slurm/install-bhaskera.sh"

echo "== 3. Installing the modulefile in $MODULES"
cp "$BUILD/slurm/modulefiles/bhaskera/$VERSION.lua" "$MODULES/$VERSION.lua"
chmod 644 "$MODULES/$VERSION.lua"
echo "   The default version is still: $(cat "$MODULES/.modulerc.lua" 2>/dev/null | head -1)"
echo "   To make $VERSION the default, change that line yourself."

echo "== 4. Checking the new module"
bash -lc "module --ignore_cache avail bhaskera > /dev/null 2>&1; module --ignore_cache load bhaskera/$VERSION && python -c 'import bhaskera, importlib.metadata as m; print(\"bhaskera\", m.version(\"bhaskera\"), \"loaded from\", __import__(\"os\").environ[\"BHASKERA_HOME\"])' && bhaskera-dashboard --help > /dev/null && echo 'the dashboard command works'"

cat <<MESSAGE

Done. Users can load it with:  module load bhaskera/$VERSION

If "module load" says the module is unknown, the system's module cache is out of date. Ask the administrators to refresh it, or try
once with:  module --ignore_cache load bhaskera/$VERSION
MESSAGE
