#!/bin/bash
# Judge a trained model, or test the code it writes.
#     ./submit.sh judge --run <run id> --judge-model <folder> --mode pairwise|rubric|code
#SBATCH --job-name=bhaskera-judge
#SBATCH --output=logs/%x_%j.out

set -uo pipefail

if [[ -z "${BHASKERA_DIR:-}" ]]; then
    echo "BHASKERA_DIR is not set. Load the module (module load bhaskera) and submit again."
    exit 1
fi
source "$BHASKERA_DIR/bhaskera-activate.sh"

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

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

if [[ -z "$QUESTIONS" ]]; then
    if [[ "$MODE" == "code" ]]; then
        QUESTIONS="$BHASKERA_DIR/configs/eval/code_tasks_sample.jsonl"
    else
        QUESTIONS="$BHASKERA_DIR/configs/eval/judge_prompts_sample.jsonl"
    fi
fi

FOUND="$(python -m bhaskera.launcher.evaluate where "$RUN")"
if [[ $? -ne 0 || -z "$FOUND" ]]; then
    echo "Could not find run $RUN in MLflow."
    exit 1
fi
read -r BASE_MODEL ADAPTER RUN_ID <<< "$FOUND"      # the run id is the real one even when you gave a registered name

TUNED_MODEL=""
if [[ "$ADAPTER" == "-" ]]; then     # every weight was trained: the run's model and its base are two folders, answered one after the other
    TUNED_MODEL="$BASE_MODEL"
    BASE_MODEL="$(python -c 'import sys; from bhaskera.launcher import fullmodel; print(fullmodel.original(sys.argv[1]))' "$TUNED_MODEL")"
    if [[ -z "$BASE_MODEL" ]]; then
        echo "Run $RUN has no saved model, so there is nothing to test."
        exit 1
    fi
fi

ENGINE="transformers"
if python -c 'import sys; from bhaskera.launcher import serve_vllm; sys.exit(0 if serve_vllm.available() else 1)' 2>/dev/null; then
    ENGINE="vllm"
fi

GPU_COUNT="$(nvidia-smi -L 2>/dev/null | wc -l)"
if [[ "$MODE" != "code" && "$GPU_COUNT" -lt 2 ]]; then
    echo "Judging needs two GPUs on the node (one per model); this node has $GPU_COUNT."
    exit 1
fi

# A judge too big for one GPU (a 72B model is about 145 GB) gets every GPU of the node, after your model has answered
BIG_JUDGE=""
ALL_GPUS="$(seq -s, 0 $(( GPU_COUNT - 1 )))"
if [[ "$MODE" != "code" ]]; then
    JUDGE_GB="$(du -scLb "$JUDGE_MODEL"/*.safetensors "$JUDGE_MODEL"/*.bin 2>/dev/null | tail -1 | awk '{printf "%d", $1 / 1073741824}')"
    GPU_GB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | awk '{printf "%d", $1 / 1024}')"
    if [[ "${JUDGE_GB:-0}" -gt 0 && "${GPU_GB:-0}" -gt 0 ]]; then
        # the weights and some room for the answers being judged: about three quarters of the memory at most
        if (( JUDGE_GB * 4 > GPU_GB * GPU_COUNT * 3 )); then
            echo "The judge needs about $JUDGE_GB GB for its weights; the $GPU_COUNT GPUs of this node have $(( GPU_GB * GPU_COUNT )) GB."
            echo "Use a smaller judge (a 32B model fits), or a quantised (AWQ or GPTQ) copy of this one."
            exit 1
        fi
        if (( JUDGE_GB * 4 > GPU_GB * 3 )); then
            BIG_JUDGE=1
            echo "  judge:     about $JUDGE_GB GB, so it runs on all $GPU_COUNT GPUs once your model has answered"
        fi
    fi
fi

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
echo "  model:     ${TUNED_MODEL:-$BASE_MODEL}"
[[ -z "$TUNED_MODEL" ]] && echo "  adapter:   $ADAPTER"
echo "  mode:      $MODE"
echo "  questions: $QUESTIONS"
echo "  engine:    $ENGINE"

ANSWER_GPU=1
if [[ "$GPU_COUNT" -lt 2 ]]; then
    ANSWER_GPU=0
fi
if [[ -n "$TUNED_MODEL" ]]; then
    start_server "$ANSWER_GPU" "$ANSWER_PORT" answers_server.log --model "$TUNED_MODEL" --max-model-len 4096
else
    start_server "$ANSWER_GPU" "$ANSWER_PORT" answers_server.log --model "$BASE_MODEL" --adapter "$ADAPTER" --max-model-len 4096
fi
TUNED_SERVER="${SERVER_PIDS[-1]}"

start_judge() {
    start_server "$1" "$JUDGE_PORT" judge_server.log --model "$JUDGE_MODEL" --max-model-len 8192 "${@:2}"
    if ! wait_until_ready "$JUDGE_PORT"; then
        echo "The judge model did not start. The end of its log:"
        tail -20 "$RESULTS/judge_server.log"
        exit 1
    fi
}

stop_server() {
    kill -TERM -- "-$1" 2>/dev/null
    for attempt in $(seq 1 60); do       # its GPU memory has to be free before the next model loads
        kill -0 -- "-$1" 2>/dev/null || break
        sleep 2
    done
}

if [[ "$MODE" != "code" && -z "$BIG_JUDGE" ]]; then
    start_judge 0
fi

if ! wait_until_ready "$ANSWER_PORT"; then
    echo "Your model did not start. The end of its log:"
    tail -20 "$RESULTS/answers_server.log"
    exit 1
fi

LIMIT_OPTION=()
if [[ -n "$LIMIT" ]]; then
    LIMIT_OPTION=(--limit "$LIMIT")
fi

ANSWERS=(--url "http://127.0.0.1:$ANSWER_PORT")
if [[ -n "$TUNED_MODEL" && "$MODE" != "code" ]]; then
    python -m bhaskera.launcher.judge answers --prompts "$QUESTIONS" "${LIMIT_OPTION[@]}" --side tuned \
        --url "http://127.0.0.1:$ANSWER_PORT" --out "$RESULTS/answers_tuned.jsonl" || exit 1
    stop_server "$TUNED_SERVER"
    start_server "$ANSWER_GPU" "$ANSWER_PORT" base_server.log --model "$BASE_MODEL" --max-model-len 4096
    if ! wait_until_ready "$ANSWER_PORT"; then
        echo "The base model did not start. The end of its log:"
        tail -20 "$RESULTS/base_server.log"
        exit 1
    fi
    python -m bhaskera.launcher.judge answers --prompts "$RESULTS/answers_tuned.jsonl" --side base \
        --url "http://127.0.0.1:$ANSWER_PORT" --out "$RESULTS/answers.jsonl" || exit 1
    ANSWERS=(--answers "$RESULTS/answers.jsonl")
    ANSWER_SERVER="${SERVER_PIDS[-1]}"
elif [[ -n "$BIG_JUDGE" ]]; then         # one server with the adapter answers as both models, before the judge needs its GPU
    python -m bhaskera.launcher.judge answers --prompts "$QUESTIONS" "${LIMIT_OPTION[@]}" --side both \
        --url "http://127.0.0.1:$ANSWER_PORT" --out "$RESULTS/answers.jsonl" || exit 1
    ANSWERS=(--answers "$RESULTS/answers.jsonl")
    ANSWER_SERVER="$TUNED_SERVER"
fi

if [[ -n "$BIG_JUDGE" ]]; then
    stop_server "$ANSWER_SERVER"
    start_judge "$ALL_GPUS" --gpus "$GPU_COUNT" --tensor-parallel "$GPU_COUNT"
fi

if [[ "$MODE" == "pairwise" ]]; then
    python -m bhaskera.launcher.judge run --prompts "$QUESTIONS" "${LIMIT_OPTION[@]}" \
        "${ANSWERS[@]}" --judge-url "http://127.0.0.1:$JUDGE_PORT" \
        --out "$RESULTS/verdicts" --mlflow-run "$RUN_ID"
elif [[ "$MODE" == "rubric" ]]; then
    python -m bhaskera.launcher.judge run --prompts "$QUESTIONS" "${LIMIT_OPTION[@]}" --rubric \
        "${ANSWERS[@]}" --judge-url "http://127.0.0.1:$JUDGE_PORT" \
        --out "$RESULTS/verdicts" --mlflow-run "$RUN_ID"
else
    python -m bhaskera.launcher.codetests run --tasks "$QUESTIONS" "${LIMIT_OPTION[@]}" --allow-run-code \
        --url "http://127.0.0.1:$ANSWER_PORT" \
        --out "$RESULTS/code" --mlflow-run "$RUN_ID"
fi
STATUS=$?

echo "=== judge exit code: $STATUS ==="
echo "Results are in $RESULTS"
