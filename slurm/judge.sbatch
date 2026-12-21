#!/bin/bash
#
# Judge a trained model, or test the code it writes.
#
# You normally start this through submit.sh, for example:
#
#     ./submit.sh judge --run my-model@champion --judge-model /path/to/Qwen3-14B --mode pairwise
#
# Modes:
#     pairwise   a stronger "judge" model reads your tuned answer and the base answer, and says which is better
#     rubric     the judge gives each answer a score from 1 to 10
#     code       no judge: the code your model writes is run against small tests
#
# What happens in the job:
#     1. Your trained model (base model + adapter) is started on GPU 1.
#     2. The judge model is started on GPU 0 (not needed for "code").
#     3. The questions are asked, the answers are judged, and a report is written to results/judge_<job id>/.
#        The scores are also saved with your training run in MLflow.
#
#SBATCH --job-name=bhaskera-judge
#SBATCH --output=logs/%x_%j.out

set -uo pipefail

if [[ -z "${BHASKERA_DIR:-}" ]]; then
    echo "BHASKERA_DIR is not set. Load the module (module load bhaskera) and submit again."
    exit 1
fi
source "$BHASKERA_DIR/bhaskera-activate.sh"

# Compute nodes have no internet: use only what is already on disk.
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1


# ---- Read the options ---------------------------------------------------------------------------

RUN=""            # the training run to test (a run id, or a registered name such as my-model@champion)
JUDGE_MODEL=""    # folder of the stronger model that does the judging
MODE="pairwise"   # pairwise, rubric or code
QUESTIONS=""      # a JSONL file of questions (or of code tasks); a small sample is used if empty
LIMIT=""          # use only the first N questions

while [[ $# -gt 0 ]]; do
    case "$1" in
        --run)         RUN="$2";         shift 2 ;;
        --judge-model) JUDGE_MODEL="$2"; shift 2 ;;
        --mode)        MODE="$2";        shift 2 ;;
        --file)        QUESTIONS="$2";   shift 2 ;;
        --limit)       LIMIT="$2";       shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

if [[ -z "$RUN" ]]; then
    echo "Give the run to test with --run."
    exit 1
fi

if [[ "$MODE" != "pairwise" && "$MODE" != "rubric" && "$MODE" != "code" ]]; then
    echo "--mode must be pairwise, rubric or code (it was: $MODE)."
    exit 1
fi

if [[ "$MODE" != "code" && -z "$JUDGE_MODEL" ]]; then
    echo "The $MODE mode needs a judge: give a stronger model folder with --judge-model."
    exit 1
fi

# No question file given: use the small samples that come with ExaAI.
if [[ -z "$QUESTIONS" ]]; then
    if [[ "$MODE" == "code" ]]; then
        QUESTIONS="$BHASKERA_DIR/configs/eval/code_tasks_sample.jsonl"
    else
        QUESTIONS="$BHASKERA_DIR/configs/eval/judge_prompts_sample.jsonl"
    fi
fi


# ---- Find the model and adapter of the run ------------------------------------------------------

# MLflow knows which base model the run trained and where its adapter was saved.
FOUND="$(python -m bhaskera.launcher.evaluate where "$RUN")"
if [[ $? -ne 0 || -z "$FOUND" ]]; then
    echo "Could not find run $RUN in MLflow."
    exit 1
fi
read -r BASE_MODEL ADAPTER RUN_ID <<< "$FOUND"      # the run id is the real one even when you gave a registered name

if [[ "$ADAPTER" == "-" ]]; then
    echo "Run $RUN has no saved adapter, so there is nothing to test."
    exit 1
fi


# ---- Start the two models -----------------------------------------------------------------------

# vLLM answers faster; the plain engine works everywhere.
ENGINE="transformers"
if python -c 'import sys; from bhaskera.launcher import serve_vllm; sys.exit(0 if serve_vllm.available() else 1)' 2>/dev/null; then
    ENGINE="vllm"
fi

GPU_COUNT="$(nvidia-smi -L 2>/dev/null | wc -l)"
if [[ "$MODE" != "code" && "$GPU_COUNT" -lt 2 ]]; then
    echo "Judging needs two GPUs on the node (one per model); this node has $GPU_COUNT."
    exit 1
fi

# Ports that do not clash with other jobs on the same node.
JUDGE_PORT=$(( 8011 + SLURM_JOB_ID % 1000 ))
ANSWER_PORT=$(( 8012 + SLURM_JOB_ID % 1000 ))

KIT="${SLURM_SUBMIT_DIR:-$PWD}"
RESULTS="$KIT/results/judge_${SLURM_JOB_ID}"
mkdir -p "$RESULTS"

SERVER_PIDS=()

stop_servers() {
    for pid in "${SERVER_PIDS[@]}"; do
        kill -TERM -- "-$pid" 2>/dev/null
    done
}
trap stop_servers EXIT

start_server() {
    local gpu="$1"
    local port="$2"
    local log="$3"
    shift 3
    # setsid: each server gets its own process group, so stop_servers can end it with all its helpers.
    CUDA_VISIBLE_DEVICES="$gpu" setsid bash "$KIT/serve.sbatch" "$@" --engine "$ENGINE" --port "$port" > "$RESULTS/$log" 2>&1 &
    SERVER_PIDS+=($!)
}

wait_until_ready() {
    local port="$1"
    for attempt in $(seq 1 180); do       # up to 30 minutes: a large model takes a while to load
        if curl -s -m 3 -H "Host: localhost" "http://127.0.0.1:$port/health" | grep -q ready; then
            return 0
        fi
        sleep 10
    done
    return 1
}

echo "Testing run $RUN"
echo "  model:     $BASE_MODEL"
echo "  adapter:   $ADAPTER"
echo "  mode:      $MODE"
echo "  questions: $QUESTIONS"
echo "  engine:    $ENGINE"

ANSWER_GPU=1
if [[ "$GPU_COUNT" -lt 2 ]]; then
    ANSWER_GPU=0
fi
start_server "$ANSWER_GPU" "$ANSWER_PORT" answers_server.log --model "$BASE_MODEL" --adapter "$ADAPTER" --max-model-len 4096

if [[ "$MODE" != "code" ]]; then
    start_server 0 "$JUDGE_PORT" judge_server.log --model "$JUDGE_MODEL" --max-model-len 8192
    if ! wait_until_ready "$JUDGE_PORT"; then
        echo "The judge model did not start. The end of its log:"
        tail -20 "$RESULTS/judge_server.log"
        exit 1
    fi
fi

if ! wait_until_ready "$ANSWER_PORT"; then
    echo "Your model did not start. The end of its log:"
    tail -20 "$RESULTS/answers_server.log"
    exit 1
fi


# ---- Ask, judge, report -------------------------------------------------------------------------

LIMIT_OPTION=()
if [[ -n "$LIMIT" ]]; then
    LIMIT_OPTION=(--limit "$LIMIT")
fi

if [[ "$MODE" == "pairwise" ]]; then
    python -m bhaskera.launcher.judge run --prompts "$QUESTIONS" "${LIMIT_OPTION[@]}" \
        --url "http://127.0.0.1:$ANSWER_PORT" --judge-url "http://127.0.0.1:$JUDGE_PORT" \
        --out "$RESULTS/verdicts" --mlflow-run "$RUN_ID"
elif [[ "$MODE" == "rubric" ]]; then
    python -m bhaskera.launcher.judge run --prompts "$QUESTIONS" "${LIMIT_OPTION[@]}" --rubric \
        --url "http://127.0.0.1:$ANSWER_PORT" --judge-url "http://127.0.0.1:$JUDGE_PORT" \
        --out "$RESULTS/verdicts" --mlflow-run "$RUN_ID"
else
    python -m bhaskera.launcher.codetests run --tasks "$QUESTIONS" "${LIMIT_OPTION[@]}" --allow-run-code \
        --url "http://127.0.0.1:$ANSWER_PORT" \
        --out "$RESULTS/code" --mlflow-run "$RUN_ID"
fi
STATUS=$?

echo "=== judge exit code: $STATUS ==="
echo "Results are in $RESULTS"
