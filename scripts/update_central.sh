#!/bin/bash
#
# Bring the shared install up to a newer release, in place.
#
#     bash scripts/update_central.sh v1.0.2
#
# On PARAM Rudra there is one shared version, "bhaskera/1.0.0", and it is kept up to date with this script: the name users type
# never changes, only what is inside. (To install a release as a separate new version instead, use deploy_central.sh.)
#
# Run it on a login node that has internet, as the account that owns /home/apps/bhaskera.
#
# Why updating in place is safe here:
#   - the Python environment (venv) is an editable install of src/, so switching src switches the code;
#   - it checks that the release needs the same packages as the installed one (pyproject.toml dependencies), and refuses if it does not,
#     because then the environment would have to be rebuilt;
#   - a backup of what is replaced is kept, with the commit to go back to;
#   - it refuses while ExaAI jobs are running, because they would load files from a folder that is changing.
#
set -euo pipefail

TAG="${1:?usage: bash scripts/update_central.sh <release tag, for example v1.0.2>}"
NAME="${NAME:-1.0.0}"                                    # the name of the shared install (the folder and the module)
APPS="${APPS:-/home/apps/bhaskera}"
MODULES="${MODULES:-/home/apps/AIStack/bhaskera}"
REPO="${REPO:-https://github.com/kishoryd/Bhaskera.git}"
P="$APPS/$NAME"
WORK="$APPS/build/update-$TAG"
BACKUP="$APPS/build/backup-$NAME-before-$TAG"

if [[ -e "$BACKUP" ]]; then
    echo "$BACKUP already exists, so $TAG was installed before. Look at it first: running again would overwrite the backup with the new files."
    exit 1
fi
if ! curl -s -m 8 -o /dev/null -I https://github.com; then
    echo "This node cannot reach GitHub. Run this on a login node with internet (login01, login02, login03 or login05)."
    exit 1
fi
if [[ "${FORCE:-0}" != 1 ]] && squeue -a -h -o '%k' | grep -qi bhaskera; then
    echo "ExaAI jobs are running right now. Wait until they end, or run with FORCE=1 if you are sure."
    exit 1
fi

echo "== 1. Downloading $TAG"
rm -rf "$WORK"
git clone -q --branch "$TAG" --depth 1 "$REPO" "$WORK" 2>/dev/null

echo "== 2. Checking that the installed packages still fit"
if ! diff -q <(git -C "$P/src" show HEAD:pyproject.toml | sed -n '/^dependencies/,/^]/p') <(sed -n '/^dependencies/,/^]/p' "$WORK/pyproject.toml") > /dev/null \
   || ! diff -q <(git -C "$P/src" show HEAD:slurm/requirements-paramrudra.lock) "$WORK/slurm/requirements-paramrudra.lock" > /dev/null; then
    echo "The release needs different packages than the installed one. Build it as a new version with deploy_central.sh instead."
    exit 1
fi

echo "== 3. Backup of what is about to be replaced: $BACKUP"
mkdir -p "$BACKUP"
cp -a "$P/share/kit" "$BACKUP/kit"
cp -a "$MODULES/$NAME.lua" "$BACKUP/$NAME.lua"
git -C "$P/src" rev-parse HEAD > "$BACKUP/src-commit.txt"
echo "   to go back: git -C $P/src checkout \$(cat $BACKUP/src-commit.txt), then restore $BACKUP/kit and $BACKUP/$NAME.lua"

echo "== 4. Source code: $TAG"
git -C "$P/src" fetch -q origin "refs/tags/$TAG:refs/tags/$TAG"
git -C "$P/src" checkout -q "$TAG"

echo "== 5. Job scripts, recipes, starter configs and cluster profiles (share/kit)"
KIT="$WORK/slurm"
cp "$KIT"/*.sbatch "$KIT"/submit.sh "$KIT"/make-quickstart.py "$KIT"/install-vllm.sh "$KIT"/install-sglang.sh "$P/share/kit/"
cp "$KIT"/recipes/*.yaml "$P/share/kit/recipes/"
rm -rf "$P/share/kit/configs"
cp -r "$P/src/configs" "$P/share/kit/configs"
mkdir -p "$P/share/kit/clusters"
cp "$KIT"/clusters/*.yaml "$P/share/kit/clusters/"
chmod +x "$P/share/kit/submit.sh"

echo "== 6. Modulefile (the name stays $NAME)"
VERSION="${TAG#v}"
NEWFILE="$KIT/modulefiles/bhaskera/$VERSION.lua"
sed -e "s#/home/apps/bhaskera/$VERSION#$P#g" -e "s#bhaskera/$VERSION#bhaskera/$NAME#g" -e "s#ExaAI $VERSION#ExaAI $NAME#g" \
    -e "s#\"Version: $VERSION\"#\"Version: $NAME\"#" "$NEWFILE" > "$MODULES/$NAME.lua.new"
mv "$MODULES/$NAME.lua.new" "$MODULES/$NAME.lua"
chmod 644 "$MODULES/$NAME.lua"
chmod -R a+rX "$P/src" "$P/share"
rm -rf "$WORK"

echo "== 7. Checking the module, as it will be loaded"
bash -lc "module --ignore_cache avail bhaskera > /dev/null 2>&1; module --ignore_cache load bhaskera/$NAME && python -c 'from bhaskera.launcher import serve_pick, account, ports, judge; print(\"the new code is loaded from\", serve_pick.__file__)' && bhaskera-dashboard --help > /dev/null && echo 'the dashboard command works'"

cat <<MESSAGE

Done. bhaskera/$NAME now runs $TAG, and its default-version setting is unchanged.
If "module load" says the module is unknown, the module list is a few minutes behind: try  module --ignore_cache load bhaskera/$NAME
MESSAGE
