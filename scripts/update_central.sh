#!/bin/bash
#
# Bring the shared install up to date with the code on GitHub, in place.
#
#     bash scripts/update_central.sh            # the latest code on main
#     bash scripts/update_central.sh <tag>      # or a branch, or a tag
#
# On PARAM Rudra there is one shared version, "bhaskera/1.0.0". Users type "module load bhaskera" and never have to change what they type;
# this script changes what is inside.
#
# Run it on a login node that has internet, as the account that owns /home/apps/bhaskera.
#
# Why updating in place is safe here:
#   - the Python environment (venv) is an editable install of src/, so switching src switches the code;
#   - it checks that the new code needs the same packages as the installed one, and refuses if it does not, because then the environment
#     would have to be built again (see install-bhaskera.sh);
#   - a dated backup of everything it replaces is kept, with the commit to go back to;
#   - it refuses while ExaAI jobs are running, because they would load files from a folder that is changing.
#
set -euo pipefail

REF="${1:-main}"
NAME="${NAME:-1.0.0}"                                    # the name of the shared install (the folder and the module)
APPS="${APPS:-/home/apps/bhaskera}"
MODULES="${MODULES:-/home/apps/AIStack/bhaskera}"
REPO="${REPO:-https://github.com/kishoryd/Bhaskera.git}"
P="$APPS/$NAME"
WORK="$APPS/build/update-work"
BACKUP="$APPS/build/backup-$NAME-$(date +%Y%m%d-%H%M%S)"

if ! curl -s -m 8 -o /dev/null -I https://github.com; then
    echo "This node cannot reach GitHub. Run this on a login node with internet (login01, login02, login03 or login05)."
    exit 1
fi
if [[ "${FORCE:-0}" != 1 ]] && squeue -a -h -o '%k' | grep -qi bhaskera; then
    echo "ExaAI jobs are running right now. Wait until they end, or run with FORCE=1 if you are sure."
    exit 1
fi

echo "== 1. Downloading $REF"
rm -rf "$WORK"
git clone -q "$REPO" "$WORK"
git -C "$WORK" checkout -q "$REF"
COMMIT="$(git -C "$WORK" rev-parse HEAD)"
echo "   that is commit $COMMIT"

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
git -C "$P/src" fetch -q origin
git -C "$P/src" checkout -q "$COMMIT"

echo "== 5. Job scripts, recipes, starter configs and cluster profiles (share/kit)"
KIT="$WORK/slurm"
cp "$KIT"/*.sbatch "$KIT"/submit.sh "$KIT"/make-quickstart.py "$KIT"/install-vllm.sh "$KIT"/install-sglang.sh "$P/share/kit/"
# A shipped recipe that was renamed or removed in the source goes too (shipped ones start with "# ExaAI recipe:"); others stay.
for old in "$P"/share/kit/recipes/*.yaml; do
    [[ -e "$old" && ! -e "$KIT/recipes/$(basename "$old")" ]] && head -1 "$old" | grep -q '^# ExaAI recipe:' && rm -f "$old"
done
cp "$KIT"/recipes/*.yaml "$P/share/kit/recipes/"
rm -rf "$P/share/kit/configs"
cp -r "$P/src/configs" "$P/share/kit/configs"
mkdir -p "$P/share/kit/clusters"
cp "$KIT"/clusters/*.yaml "$P/share/kit/clusters/"
chmod +x "$P/share/kit/submit.sh"
bash "$KIT/install-c-headers.sh" "$P"          # C headers for Triton on compute nodes that have none (see scripts/job_env.sh)
# Every job sources bhaskera-activate.sh, which setup.sh wrote at install time; older installs lack the line that reads job_env.sh.
if ! grep -q "scripts/job_env.sh" "$P/src/bhaskera-activate.sh"; then
    printf '%s\n' '# what a compute node needs and lacks (C headers for Triton): see scripts/job_env.sh' \
        '[[ -f "$(dirname "${BASH_SOURCE[0]}")/scripts/job_env.sh" ]] && source "$(dirname "${BASH_SOURCE[0]}")/scripts/job_env.sh"' >> "$P/src/bhaskera-activate.sh"
fi

echo "== 6. Modulefile"
cp "$KIT/modulefiles/bhaskera/$NAME.lua" "$MODULES/$NAME.lua.new"
mv "$MODULES/$NAME.lua.new" "$MODULES/$NAME.lua"
chmod 644 "$MODULES/$NAME.lua"
chmod -R a+rX "$P/src" "$P/share"
rm -rf "$WORK"

echo "== 7. Checking the module, as it will be loaded"
bash -lc "module --ignore_cache avail bhaskera > /dev/null 2>&1; module --ignore_cache load bhaskera/$NAME && python -c 'from bhaskera.launcher import serve_pick, account, ports, judge; print(\"the new code is loaded from\", serve_pick.__file__)' && bhaskera-dashboard --help > /dev/null && echo 'the dashboard command works'"

cat <<MESSAGE

Done. bhaskera/$NAME now runs commit $COMMIT, and the default-version setting is unchanged.
If "module load" says the module is unknown, the module list is a few minutes behind: try  module --ignore_cache load bhaskera/$NAME
MESSAGE
