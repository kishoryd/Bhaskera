#!/bin/bash
# Benchmark a fine-tuned model against its base model with lm-evaluation-harness. On one node the model is loaded here;
# with --nodes N (more than 1) vLLM serves it over all N nodes and the same tests ask it.
# Normally started by ./submit.sh, which picks the partition and time limit for you:
#     ./submit.sh eval --run <mlflow run id> --tasks arc_easy,hellaswag --limit 200
#     ./submit.sh eval --model <base folder> --adapter <adapter folder> --tasks mmlu
# Run  python -m bhaskera.launcher.evaluate prepare --tasks <tasks>  once on a machine with internet first: compute
# nodes usually have none, so the datasets must already be in the Hugging Face cache.
#
# The #SBATCH lines are defaults for submitting this file by hand; ./submit.sh overrides them from the cluster profile.
#SBATCH --job-name=bhaskera-eval
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=48
#SBATCH --exclusive
#SBATCH --mem=170G
#SBATCH --output=logs/%x_%j.out

set -uo pipefail
: "${BHASKERA_DIR:?export BHASKERA_DIR=<your ExaAI folder> (the module sets it)}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MLFLOW_ALLOW_FILE_STORE=true
source "$BHASKERA_DIR/bhaskera-activate.sh"

echo "=== bhaskera eval: job $SLURM_JOB_ID on $(hostname): $* ==="

# ---- Several nodes: one Ray cluster over all of them, for vLLM to split the model on (as serve.sbatch does) ----
NODES="${SLURM_NNODES:-1}"
if (( NODES > 1 )); then
    GPUS_PER_NODE="${SLURM_GPUS_ON_NODE:-2}"
    VLLM_PYTHON="$(python -c 'from bhaskera.launcher import serve_vllm; print(serve_vllm.vllm_python() or "")')"
    [[ -n "$VLLM_PYTHON" ]] || { echo "error: a benchmark on several nodes needs vLLM; install it with slurm/install-vllm.sh"; exit 1; }
    RAY="$(dirname "$VLLM_PYTHON")/ray"
    export RAY_AUTH_MODE=disabled
    nodes=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
    head_node="${nodes[0]}"
    head_ip=$(srun --nodes=1 --ntasks=1 -w "$head_node" hostname -I | awk '{print $1}')
    ray_port=$(( 6379 + SLURM_JOB_ID % 1000 ))
    export RAY_ADDRESS="${head_ip}:${ray_port}" RAY_TMPDIR="/tmp/ray_${SLURM_JOB_ID}"
    export HEADERS_COPY="$(dirname "$RAY")/../c-include"
    run_on_node() {
        local node="$1"; shift
        srun --nodes=1 --ntasks=1 -w "$node" bash -c '
            if [ ! -f /usr/include/stdlib.h ] && [ -d "$HEADERS_COPY" ]; then export CPATH="$HEADERS_COPY${CPATH:+:$CPATH}"; fi
            exec python -m bhaskera.launcher.shmclean -- "$@"   # frees the /dev/shm files the step leaves, however it ends' _ "$@"
    }
    RAY_PIDS=()
    echo "Starting Ray: head on $head_node, workers on the other $((NODES - 1)) nodes"
    run_on_node "$head_node" "$RAY" start --head --node-ip-address="$head_ip" --port="$ray_port" \
        --num-cpus="${SLURM_CPUS_PER_TASK:-8}" --num-gpus="$GPUS_PER_NODE" --include-dashboard=false --block &
    RAY_PIDS+=($!)
    for node in "${nodes[@]:1}"; do
        run_on_node "$node" "$RAY" start --address="$RAY_ADDRESS" --num-cpus="${SLURM_CPUS_PER_TASK:-8}" --num-gpus="$GPUS_PER_NODE" --block &
        RAY_PIDS+=($!)
    done
    trap 'kill "${RAY_PIDS[@]}" 2>/dev/null' EXIT
    GPUS_WANTED=$(( NODES * GPUS_PER_NODE )); GPUS_FOUND=0
    for attempt in $(seq 1 120); do
        GPUS_FOUND=$("$VLLM_PYTHON" -c 'import ray; ray.init(address="'"$RAY_ADDRESS"'", logging_level="ERROR"); print(int(ray.cluster_resources().get("GPU", 0)))' 2>/dev/null || echo 0)
        (( GPUS_FOUND >= GPUS_WANTED )) && break
        sleep 5
    done
    echo "=== Ray cluster: $GPUS_FOUND of $GPUS_WANTED GPUs on $NODES nodes ==="
fi
python -m bhaskera.launcher.evaluate run "$@"
RC=$?
echo "=== evaluation exit code: $RC ==="
if [[ $RC -ne 0 ]]; then
    JOBLOG="$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/.*StdOut=//p' | head -1)"
    [[ -n "$JOBLOG" ]] && python -m bhaskera.launcher.diagnose "$JOBLOG" --no-remember || true
fi
exit $RC
