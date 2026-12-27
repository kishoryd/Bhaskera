#!/bin/bash
# Update the shared install in place from GitHub. Run on a login node with internet, as the install's owner.
#
#     bash scripts/update_central.sh            # the release (the tag v<NAME>, or else the newest dated build v<NAME>-<date>)
#     bash scripts/update_central.sh <tag>      # another release, or main
#
# Only a version that passed every check on GitHub is installed. The folder to update is the one the module points at.
set -euo pipefail

REF="${1:-}"
NAME="${NAME:-1.0.0}"                                    # the name of the shared install (the folder and the module)
APPS="${APPS:-/home/apps/bhaskera}"
MODULES="${MODULES:-/home/apps/AIStack/bhaskera}"
REPO="${REPO:-https://github.com/kishoryd/Bhaskera.git}"
CHECKS_API="${CHECKS_API:-https://api.github.com}"
CHECKS_REPO="${CHECKS_REPO:-$REPO}"
P="$(sed -n 's/^local root = "\(.*\)".*/\1/p' "$MODULES/$NAME.lua" 2>/dev/null | head -1)"
P="${P:-$APPS/$NAME}"
WORK="$APPS/build/update-work"
BACKUP="$APPS/build/backup-$NAME-$(date +%Y%m%d-%H%M%S)"

if ! curl -s -m 8 -o /dev/null -I https://github.com; then
    echo "$(hostname) cannot reach GitHub. Run this on a login node that has internet."
    exit 1
fi
if [[ ! -d "$P/src/.git" ]]; then
    echo "No ExaAI install in $P. Make one first with install-bhaskera.sh."
    exit 1
fi
if [[ "${FORCE:-0}" != 1 ]] && squeue -a -h -o '%k' | grep -qi bhaskera; then
    echo "ExaAI jobs are running right now. Wait until they end, or run with FORCE=1 if you are sure."
    exit 1
fi

echo "== 1. Downloading ${REF:-the newest release}"
rm -rf "$WORK"
trap 'rm -rf "$WORK" "$WORK-check.py"' EXIT
git clone -q "$REPO" "$WORK"
cp "$WORK/scripts/release.py" "$WORK-check.py"           # the check comes from main, not from the version it judges
NOW="$(git -C "$P/src" rev-parse HEAD)"
if [[ -z "$REF" ]]; then
    if git -C "$WORK" rev-parse -q --verify "refs/tags/v$NAME" >/dev/null; then
        REF="v$NAME"
    else
        REF="$(git -C "$WORK" tag -l "v$NAME-*" | sort -V | tail -1)"
    fi
    [[ -n "$REF" ]] || { echo "There is no release yet. Name what to install, for example: bash scripts/update_central.sh main"; exit 1; }
    if git -C "$WORK" merge-base --is-ancestor "$REF" "$NOW" 2>/dev/null; then
        echo "Nothing to do: the install (${NOW:0:7}) already has everything in the newest release, $REF."
        exit 0
    fi
fi
git -C "$WORK" checkout -q "$REF"
COMMIT="$(git -C "$WORK" rev-parse HEAD)"
echo "   $REF is commit $COMMIT"
PY="$P/venv/bin/python"
[[ -x "$PY" ]] || PY=python3
RESULT="$("$PY" "$WORK-check.py" tested "$COMMIT" --repo "$CHECKS_REPO" --api "$CHECKS_API")" \
    || { echo "Not installed. ${RESULT:-The check results could not be read.}"; exit 1; }
echo "   $RESULT"

echo "== 2. Checking that the installed packages still fit"
if ! diff -q <(git -C "$P/src" show HEAD:pyproject.toml | sed -n '/^dependencies/,/^]/p') <(sed -n '/^dependencies/,/^]/p' "$WORK/pyproject.toml") > /dev/null \
   || ! diff -q <(git -C "$P/src" show HEAD:slurm/requirements-paramrudra.lock) "$WORK/slurm/requirements-paramrudra.lock" > /dev/null; then
    echo "The new code needs different packages than the installed one. Build the environment again with install-bhaskera.sh (PREFIX=<a new folder>)"
    echo "and point the modulefile's 'root' at it."
    exit 1
fi

echo "== 3. Backup of what is about to be replaced: $BACKUP"
mkdir -p "$BACKUP"
cp -a "$P/share/kit" "$BACKUP/kit"
cp -a "$P/src/bhaskera-activate.sh" "$BACKUP/" 2>/dev/null || true
cp -a "$MODULES/$NAME.lua" "$BACKUP/$NAME.lua"
git -C "$P/src" rev-parse HEAD > "$BACKUP/src-commit.txt"
echo "   to go back: git -C $P/src checkout \$(cat $BACKUP/src-commit.txt), then restore $BACKUP/kit and $BACKUP/$NAME.lua"

echo "== 4. Source code"
git -C "$P/src" fetch -q "$WORK" HEAD
git -C "$P/src" checkout -q "$COMMIT"

echo "== 5. Job scripts, recipes, starter configs and cluster profiles (share/kit)"
KIT="$WORK/slurm"
cp "$KIT"/*.sbatch "$KIT"/submit.sh "$KIT"/make-quickstart.py "$KIT"/install-vllm.sh "$P/share/kit/"
for old in "$P"/share/kit/recipes/*.yaml; do
    [[ -e "$old" && ! -e "$KIT/recipes/$(basename "$old")" ]] && head -1 "$old" | grep -q '^# ExaAI recipe:' && rm -f "$old"
done
cp "$KIT"/recipes/*.yaml "$P/share/kit/recipes/"
rm -rf "$P/share/kit/configs"
cp -r "$P/src/configs" "$P/share/kit/configs"
mkdir -p "$P/share/kit/clusters"
cp "$KIT"/clusters/*.yaml "$P/share/kit/clusters/"
chmod +x "$P/share/kit/submit.sh"
[[ -d "$P/c-headers" ]] || bash "$KIT/install-c-headers.sh" "$P"          # C headers for Triton on compute nodes that have none (see scripts/job_env.sh)
if ! grep -q "scripts/job_env.sh" "$P/src/bhaskera-activate.sh"; then
    printf '%s\n' '# what a compute node needs and lacks (C headers for Triton): see scripts/job_env.sh' \
        '[[ -f "$(dirname "${BASH_SOURCE[0]}")/scripts/job_env.sh" ]] && source "$(dirname "${BASH_SOURCE[0]}")/scripts/job_env.sh"' >> "$P/src/bhaskera-activate.sh"
fi

echo "== 6. Modulefile"
sed "s|^local root = \".*\"|local root = \"$P\"|" "$KIT/modulefiles/bhaskera/$NAME.lua" > "$MODULES/$NAME.lua.new"
grep -q "^local root = \"$P\"" "$MODULES/$NAME.lua.new"
mv "$MODULES/$NAME.lua.new" "$MODULES/$NAME.lua"
chmod 644 "$MODULES/$NAME.lua"
chmod -R a+rX "$P/src" "$P/share"

echo "== 7. Checking the module, as it will be loaded"
bash -lc "module --ignore_cache avail bhaskera > /dev/null 2>&1; module --ignore_cache load bhaskera/$NAME && python -c 'from bhaskera.launcher import serve_pick, account, ports, judge; print(\"the new code is loaded from\", serve_pick.__file__)' && bhaskera-dashboard --help > /dev/null && echo 'the dashboard command works'"

cat <<MESSAGE

Done. bhaskera/$NAME now runs $REF (commit $COMMIT), and the default-version setting is unchanged.
If "module load" says the module is unknown, the module list is a few minutes behind: try  module --ignore_cache load bhaskera/$NAME
MESSAGE
