#!/bin/bash
# Submit an ExaAI job with the right partition and time limit (from the cluster profile).
#
#   ./submit.sh <recipe.yaml> <nodes> [hours]      training (runs bhaskera-preflight first)
#   ./submit.sh tokenize <tokenize.yaml>           tokenise data (1 node)
#   ./submit.sh tool export merge --run <id> --out <folder>     merged Hugging Face folder (CPU job)
#   ./submit.sh tool data_tools clean <in> <out.jsonl> [--mask-pii]   clean a data file (CPU job)
#   ./submit.sh tool data_tools split <in> --test-fraction 0.02     split into train, validation and test files (CPU job)
#   ./submit.sh serve --run <id> [--engine ray|vllm|sglang|auto] [--nodes N] [--checkpoint STEP]   chat server for a trained model (or one of its saved steps)
#   ./submit.sh eval --run <id> --tasks arc_easy,hellaswag [--limit N]    benchmark a trained model against its base
#   ./submit.sh judge --run <id> --judge-model <folder> --mode pairwise|rubric|code   judge or code-test a model (1 GPU node)
#   ./submit.sh resume --run <run id> [--step N] [--nodes N] [--hours H]
#                                                  continue a run that stopped, from its last (or an earlier) checkpoint
#   ./submit.sh recommend <model folder or name> [--tokens N --hours H] [--full]
#                                                  advice: method, parallelism, nodes and the recipe to start from (submits nothing)
#   ./submit.sh --gpu h100 <any of the above>      on a cluster with several GPU types (cluster profile gpu_types): which one
#
# Needs:  export BHASKERA_DIR=/scratch/<project>/<username>/ExaAI
#         SLURM_ACCOUNT is optional. If you do not set it, your account is looked up in Slurm (your login name if it is an account,
#         otherwise your default account). To use another one: export SLURM_ACCOUNT=<account>
# Optional: export BHASKERA_EXCLUDE=node1,node2  keep jobs off faulty nodes (passed as sbatch --exclude)
set -euo pipefail
cd "$(dirname "$0")"
# --gpu <type> (first, before the mode): the GPU type of the job when the cluster profile lists several (gpu_types).
if [[ "${1:-}" == "--gpu" ]]; then
    [[ -n "${2:-}" ]] || { echo "usage: ./submit.sh --gpu <type> <the usual arguments>  (types: python -m bhaskera.launcher.cluster_profile gpus)"; exit 1; }
    export BHASKERA_GPU="$2"; shift 2
fi
# This folder is the user's run folder: everything the user creates stays in it (see src/bhaskera/paths.py). A copy a user already keeps in the
# home folder (~/mlflow-runs, ~/.cache/huggingface) is used until a copy or a link exists here, so that no run disappears.
export BHASKERA_WORKDIR="$PWD"
# Follow the module: bring this folder's job scripts up to the shared kit's (python -m bhaskera.paths refresh; a changed copy is kept as
# <name>.before-<date>), and start again if submit.sh itself changed.
if [[ -z "${BHASKERA_REFRESHED:-}" ]] && command -v python >/dev/null; then
    UPDATED="$(python -m bhaskera.paths refresh "$PWD" 2>/dev/null || true)"
    if [[ -n "$UPDATED" ]]; then
        echo "$UPDATED"
        [[ "$UPDATED" == *submit.sh* ]] && BHASKERA_REFRESHED=1 exec ./submit.sh "$@"
    fi
fi
# Remember this folder (newest first, at most 8), so that the dashboard opens here even when it is started from another folder or node.
if [[ -w "$PWD" ]] && mkdir -p "$HOME/.bhaskera" 2>/dev/null; then
    { echo "$PWD"; { grep -vxF "$PWD" "$HOME/.bhaskera/workdirs" 2>/dev/null || true; } | head -7; } > "$HOME/.bhaskera/.workdirs.$$" \
        && mv -f "$HOME/.bhaskera/.workdirs.$$" "$HOME/.bhaskera/workdirs" || rm -f "$HOME/.bhaskera/.workdirs.$$"
fi
if [[ -z "${MLFLOW_TRACKING_URI:-}" ]]; then
    if [[ -e "$PWD/mlflow-runs" || ! -e "$HOME/mlflow-runs" ]]; then export MLFLOW_TRACKING_URI="file://$PWD/mlflow-runs"; else export MLFLOW_TRACKING_URI="file://$HOME/mlflow-runs"; fi
fi
if [[ -z "${HF_HOME:-}" && -z "${HF_DATASETS_CACHE:-}" ]]; then
    if [[ -e "$PWD/.cache/huggingface" || ! -e "$HOME/.cache/huggingface" ]]; then export HF_HOME="$PWD/.cache/huggingface"; fi
fi
: "${BHASKERA_DIR:?export BHASKERA_DIR=/scratch/<project>/<username>/ExaAI}"
# Which Slurm account to charge. Do not assume it is the login name: on some clusters it is a project name.
if [[ -z "${SLURM_ACCOUNT:-}" ]]; then
    SLURM_ACCOUNT="$(python -m bhaskera.launcher.account 2>/dev/null || true)"
    SLURM_ACCOUNT="${SLURM_ACCOUNT:-$(id -un)}"       # Slurm could not be asked: the login name, as before
fi
export SLURM_ACCOUNT
[[ -f "$BHASKERA_DIR/bhaskera-activate.sh" ]] || { echo "$BHASKERA_DIR/bhaskera-activate.sh is missing: run setup.sh there first (it writes this file for the installation)"; exit 1; }
mkdir -p logs
EXCL=()
# Keep jobs off nodes that earlier jobs of yours found faulty (see: python -m bhaskera.launcher.bad_nodes), and
# off the ones in BHASKERA_EXCLUDE.
SKIP="$(python -m bhaskera.launcher.bad_nodes exclude --extra "${BHASKERA_EXCLUDE:-}" 2>/dev/null || echo "${BHASKERA_EXCLUDE:-}")"
if [[ -n "$SKIP" ]]; then
    EXCL=(--exclude="$SKIP")
    [[ "$SKIP" != "${BHASKERA_EXCLUDE:-}" ]] && echo "skipping nodes that failed before: ${SKIP}"
fi

# DRY_RUN=1 runs every check (partition limits, preflight) and stops before sbatch; the dashboard's "Check first" uses it.
# Slurm job names follow one pattern: bhaskera-<task>-<what it works on>, e.g. bhaskera-train-qwen3-14b-lora-fsdp.
job_name() {   # <task> <name>: lower case, only letters, digits, dots, dashes and underscores
    local n; n="$(tr 'A-Z' 'a-z' <<<"${2:-}" | tr -c 'a-z0-9._\n-' '-' | sed 's/--*/-/g; s/^-//; s/-$//' | cut -c1-60)"
    echo "bhaskera-$1${n:+-$n}"
}
arg_value() {  # <option> <args...>: the value after the option (--run abc or --run=abc)
    local want="$1"; shift
    while [[ $# -gt 0 ]]; do
        case "$1" in "$want") echo "${2:-}"; return;; "$want="*) echo "${1#*=}"; return;; esac
        shift
    done
}

sb() {
    if [[ "${DRY_RUN:-0}" == 1 ]]; then
        echo "dry run: every check passed; nothing was submitted" >&2
        echo "dry"
        return 0
    fi
    local output
    if output=$(sbatch --parsable "$@" 2>&1); then
        echo "$output"
        return 0
    fi
    echo "$output" >&2
    # A refused account is the most common first-job problem: say which accounts the user has.
    if grep -qiE "invalid account|account.*(not found|invalid)|not a valid account" <<< "$output"; then
        python -m bhaskera.launcher.account explain >&2 || true
    fi
    return 1
}

# A recipe may name a Hugging Face model or dataset (model.name: owner/name, data.train_path: hf://owner/name). They are downloaded here, on the
# login node (compute nodes have no internet), and the job uses a resolved copy of the recipe. A dry run only says what would be downloaded.
fetch_names() {                       # sets FETCHED to the recipe the job should use; ends the script itself for a dry run
    local rc
    FETCHED="$(BHASKERA_NO_FETCH=$([[ "${DRY_RUN:-0}" == 1 ]] && echo 1 || echo 0) python -m bhaskera.launcher.fetch "$1")"; rc=$?
    if [[ $rc -eq 10 ]]; then echo "dry run: the recipe names Hugging Face repositories that would be downloaded (above); run without DRY_RUN to download and check the rest" >&2; exit 0; fi
    [[ $rc -eq 0 ]] || exit 1
}

if [[ "${1:-}" == "recommend" ]]; then
    shift
    source "$BHASKERA_DIR/bhaskera-activate.sh"
    exec python -m bhaskera.launcher.recommend "$@"
fi

if [[ "${1:-}" == "tool" ]]; then
    # A file tool as a CPU job (it may read and write large files):
    #     ./submit.sh tool export merge --run <run id> --out <folder>
    #     ./submit.sh tool data_tools clean <input> <output.jsonl> [--mask-pii]
    # The job goes to the cluster's default partition, or to BHASKERA_CPU_PARTITION if you set it.
    shift
    TOOL="${1:-}"
    if [[ "$TOOL" != "export" && "$TOOL" != "data_tools" ]]; then
        echo "usage: ./submit.sh tool export merge --run <run id> --out <folder>"
        echo "       ./submit.sh tool data_tools clean <input> <output.jsonl> [--mask-pii]"
        exit 1
    fi

    PARTITION_OPTION=()
    if [[ -n "${BHASKERA_CPU_PARTITION:-}" ]]; then
        PARTITION_OPTION=(--partition="$BHASKERA_CPU_PARTITION")
    fi

    jid=$(sb -A "$SLURM_ACCOUNT" "${EXCL[@]}" "${PARTITION_OPTION[@]}" --comment="bhaskera-tool" --job-name="$(job_name tool "$TOOL")" tool.sbatch "$@")
    if [[ "$jid" == dry ]]; then
        exit 0
    fi
    echo "submitted job $jid: $TOOL (CPU)"
    echo "follow it:  tail -f logs/$(job_name tool "$TOOL")_${jid}.out"
    exit
fi

if [[ "${1:-}" == "tokenize" ]]; then
    cfg="${2:?usage: ./submit.sh tokenize <tokenize.yaml>}"
    fetch_names "$cfg"; cfg="$FETCHED"

# The GPU type: the recipe's (resources.gpu, chosen when it was made, since batch size and parallelism depend on it),
# unless --gpu asks for another one; then the preflight below checks the recipe still fits those GPUs.
RECIPE_GPU="$(python -m bhaskera.launcher.cluster_profile recipe-gpu "$cfg" 2>/dev/null || true)"
if [[ -n "$RECIPE_GPU" ]]; then
    if [[ -z "${BHASKERA_GPU:-}" ]]; then
        export BHASKERA_GPU="$RECIPE_GPU"
    elif [[ "$BHASKERA_GPU" != "$RECIPE_GPU" ]]; then
        echo "note: $(basename "$cfg") was made for $RECIPE_GPU GPUs; this job asks for $BHASKERA_GPU (batch size and parallelism may need changing)"
    fi
fi
    out="$(sbatch -A "$SLURM_ACCOUNT" "${EXCL[@]}" --job-name="$(job_name tokenize "$(basename "$cfg" .yaml)")" tokenize.sbatch "$cfg")" || { echo "$out"; exit 1; }
    echo "$out"
    jid="$(grep -o '[0-9]\+$' <<<"$out" | tail -1)"
    echo "submitted job $jid: tokenization (CPU)"
    echo "follow it:  tail -f logs/$(job_name tokenize "$(basename "$cfg" .yaml)")_${jid}.out"
    exit
fi

if [[ "${1:-}" == "resume" ]]; then
    shift
    [[ $# -gt 0 ]] || { echo "usage: ./submit.sh resume --run <mlflow run id> [--step N] [--nodes N] [--hours H]"; exit 1; }
    source "$BHASKERA_DIR/bhaskera-activate.sh"
    # the recipe, nodes and time of the stopped job, and the checkpoint to continue from (or the reason it cannot be done)
    plan="$(python -m bhaskera.launcher.resume plan "$@" --submit-dir "$PWD")" || exit 1
    read -r r_recipe r_nodes r_hours r_step r_run <<< "$plan"
    [[ "$r_step" != "0" ]] && export BHASKERA_RESUME_STEP="$r_step"
    export BHASKERA_RESUME_OF="$r_run"
    set -- "$r_recipe" "$r_nodes" "$r_hours"
fi

if [[ "${1:-}" == "eval" || "${1:-}" == "serve" || "${1:-}" == "judge" ]]; then
    what="$1"; shift
    [[ $# -gt 0 ]] || { echo "usage: ./submit.sh $what --run <mlflow run id> ..."; exit 1; }
    source "$BHASKERA_DIR/bhaskera-activate.sh"
    # serve --engine auto: the engine (and, for a model that needs several nodes, --nodes) is chosen here, from the model and --context-len.
    if [[ "$what" == "serve" ]] && printf '%s\n' "$@" | grep -qx -- '--engine=auto\|auto'; then
        RESOLVED="$(python -m bhaskera.launcher.serve_pick resolve "$@")" || { echo "$RESOLVED"; exit 1; }
        eval "set -- $RESOLVED"
        echo "engine chosen: $(printf '%s ' "$@" | grep -o -- '--engine [a-z]*')"
    fi
    NODES=1
    for ((i = 1; i <= $#; i++)); do if [[ "${!i}" == "--nodes" ]]; then j=$((i + 1)); NODES="${!j}"; fi; done
    # The nodes of the job and the partition they go to (cluster profile). EVAL_HOURS / SERVE_HOURS set the time limit (default 2 h).
    read -r part max gpn cpn net mem gres cons venv <<< "$(python -m bhaskera.launcher.cluster_profile plan "$NODES")"
    if [[ "$what" == "eval" ]]; then hours="${EVAL_HOURS:-2}"; elif [[ "$what" == "judge" ]]; then hours="${JUDGE_HOURS:-2}"; else hours="${SERVE_HOURS:-2}"; fi
    [[ "$max" != "-" ]] && (( hours > ${max%.*} )) && hours=${max%.*}
    EXTRA=(--nodes="$NODES")
    [[ "$part" != "-" ]] && EXTRA+=(--partition="$part")
    [[ "$gpn" != "-" ]]  && EXTRA+=(--gres="$gres")
    [[ "${cons:--}" != "-" ]] && EXTRA+=(--constraint="$cons")
    [[ "${venv:--}" != "-" ]] && export BHASKERA_VENV="$venv"
    [[ "$cpn" != "-" ]]  && EXTRA+=(--cpus-per-task="$cpn")
    [[ "$mem" != "-" ]]  && EXTRA+=(--mem="$mem")
    if [[ -n "${BHASKERA_JOB_NODELIST:-}" ]]; then EXTRA+=(--nodelist="$BHASKERA_JOB_NODELIST"); EXCL=(); fi
    python -m bhaskera.launcher.qos check "$NODES" "$hours" || { echo "not submitted: see the note above"; exit 1; }
    # named after the model: a registered/base model folder, else the first 8 characters of the MLflow run id
    target="$(arg_value --model "$@")"; target="${target%/}"; target="${target##*/}"
    [[ -z "$target" ]] && { target="$(arg_value --run "$@")"; target="${target:0:8}"; }
    jname="$(job_name "$what" "$target")"
    jid=$(sb -A "$SLURM_ACCOUNT" "${EXCL[@]}" "${EXTRA[@]}" --comment="bhaskera-$what" --job-name="$jname" --time="${hours}:00:00" "$what.sbatch" "$@")
    [[ "$jid" == dry ]] && exit 0
    if [[ "$what" == "judge" ]]; then
        echo "submitted job $jid: judge / code tests, ${part:+$part, }${hours} h"
        echo "follow it:  tail -f logs/${jname}_${jid}.out"
    elif [[ "$what" == "eval" ]]; then
        echo "submitted job $jid: evaluation, ${part:+$part, }${hours} h"
        echo "follow it:  tail -f logs/${jname}_${jid}.out"
    else
        echo "submitted job $jid: endpoint, ${part:+$part, }${hours} h"
        echo "Loading the model takes a few minutes. Then open the ExaAI dashboard (bhaskera-dashboard ray): the chat window appears."
        echo "follow it:  tail -f logs/${jname}_${jid}.out"
    fi
    exit
fi

cfg="${1:?usage: ./submit.sh <recipe.yaml> <nodes> [hours]}"
nodes="${2:?usage: ./submit.sh <recipe.yaml> <nodes> [hours]}"
hours="${3:-}"

source "$BHASKERA_DIR/bhaskera-activate.sh"
fetch_names "$cfg"; cfg="$FETCHED"

# Where a job of this size goes, and what each node offers, come from the cluster profile
# (slurm/clusters/*.yaml, found through $BHASKERA_CLUSTER_PROFILE or ~/.bhaskera/cluster.yaml).
# Without a profile: $BHASKERA_PARTITION (else the cluster's default partition), and the hours you give.
plan="$(python -m bhaskera.launcher.cluster_profile plan "$nodes")" || exit 1
read -r part max gpn cpn net mem gres cons venv <<< "$plan"
[[ "$part" == "-" ]] && part=""
if [[ "$max" == "-" ]]; then
    : "${hours:?give the hours: ./submit.sh <recipe.yaml> <nodes> <hours> (no partition limit is known for this cluster)}"
else
    hours="${hours:-$max}"
    if (( hours > ${max%.*} )); then
        echo "note: ${part:-the partition} allows at most ${max} h; using ${max} h (checkpoints let the next job resume)"
        hours=${max%.*}
    fi
fi
gpus_total=""
[[ "$gpn" != "-" ]] && gpus_total=$(( gpn * nodes ))

# Pipeline recipes need GPUs divisible by the number of stages.
stages=$(awk '/^[[:space:]]*stages:/ {print $2; exit}' "$cfg")
if [[ -n "$gpus_total" ]] && grep -qE '^[[:space:]]*strategy:[[:space:]]*"?pipeline' "$cfg" && [[ -n "$stages" ]] && (( gpus_total % stages )); then
    echo "pipeline with $stages stages needs a GPU count divisible by $stages; $nodes nodes = $gpus_total GPUs"
    exit 1
fi

# The partition's QoS limits the hours of a job and how many jobs one user may have submitted and running.
echo "== partition limits =="
if ! python -m bhaskera.launcher.qos check "$nodes" "$hours"; then
    echo "not submitted: see the note above (SKIP_QOS_CHECK=1 submits anyway)"
    [[ "${SKIP_QOS_CHECK:-0}" == 1 ]] || exit 1
fi

echo "== preflight (login node, a few seconds) =="
if ! python -m bhaskera.launcher.preflight --config "$cfg" --num-gpus "${gpus_total:-0}"; then
    echo "preflight reported FAIL: fix the items above, or rerun with SKIP_PREFLIGHT=1 to submit anyway"
    [[ "${SKIP_PREFLIGHT:-0}" == 1 ]] || exit 1
fi

name=$(job_name train "$(basename "$cfg" .yaml)")
# What the profile knows overrides the defaults written in train.sbatch.
EXTRA=()
[[ -n "$part" ]]      && EXTRA+=(--partition="$part")
[[ "$gpn" != "-" ]]   && EXTRA+=(--gres="$gres")
[[ "${cons:--}" != "-" ]] && EXTRA+=(--constraint="$cons")
[[ "${venv:--}" != "-" ]] && export BHASKERA_VENV="$venv"     # the GPU nodes need another Python environment (other CPU)
[[ "$cpn" != "-" ]]   && EXTRA+=(--cpus-per-task="$cpn")
[[ "$mem" != "-" ]]   && EXTRA+=(--mem="$mem")
# Nodes chosen by name on the page ($BHASKERA_JOB_NODELIST): Slurm runs the job on them (and adds others when fewer are named).
if [[ -n "${BHASKERA_JOB_NODELIST:-}" ]]; then EXTRA+=(--nodelist="$BHASKERA_JOB_NODELIST"); EXCL=(); fi
jid=$(sb -A "$SLURM_ACCOUNT" "${EXCL[@]}" "${EXTRA[@]}" --comment=bhaskera --job-name="$name" --nodes="$nodes" \
      --time="${hours}:00:00" train.sbatch "$cfg")
[[ "$jid" == dry ]] && exit 0
echo "submitted job $jid: $name on $nodes nodes${gpus_total:+ ($gpus_total GPUs)}${part:+, $part}, ${hours} h"
echo "follow it:  tail -f logs/${name}_${jid}.out | grep --line-buffered -E '\[step|eval|exit code'"
