#!/bin/bash
# Chat with a fine-tuned model on a GPU node: loads the base model and its adapter and serves a small chat API on the node.
# Normally started by ./submit.sh, which picks the partition and time limit for you:
#     ./submit.sh serve --run <mlflow run id>
#     ./submit.sh serve --model <base folder> --adapter <adapter folder>
# The ExaAI dashboard (bhaskera-dashboard ray) links the server by itself and shows a chat window for it.
# The server stops when the time limit ends (SERVE_HOURS, default 2) or when you cancel the job.
#
# The #SBATCH lines are defaults for submitting this file by hand; ./submit.sh overrides them from the cluster profile.
#SBATCH --job-name=bhaskera-serve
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
source "$BHASKERA_DIR/bhaskera-activate.sh"

echo "=== bhaskera serve: job $SLURM_JOB_ID on $(hostname): $* ==="

# Which engine was asked for? (ray is the default; the choice is also passed on to the server below.)
ENGINE=ray
for ((i = 1; i <= $#; i++)); do
    if [[ "${!i}" == "--engine" ]]; then
        j=$((i + 1))
        ENGINE="${!j}"
    fi
done
NODES="${SLURM_NNODES:-1}"


# ---- One node: just start the server ------------------------------------------------------------

if (( NODES == 1 )); then
    python -m bhaskera.launcher.serve "$@"
    STATUS=$?
    echo "=== server stopped, exit code: $STATUS ==="
    exit $STATUS
fi


# ---- SGLang on several nodes --------------------------------------------------------------------

if [[ "$ENGINE" == "sglang" ]]; then
    # SGLang starts one process on every node by itself; the first node also runs the chat server.
    srun --nodes="$NODES" --ntasks="$NODES" --ntasks-per-node=1 python -m bhaskera.launcher.serve "$@" --nodes "$NODES"
    STATUS=$?
    echo "=== server stopped, exit code: $STATUS ==="
    exit $STATUS
fi


# ---- Ray Serve or vLLM on several nodes ---------------------------------------------------------
#
# Both run on a Ray cluster made of all the nodes of this job. Ray Serve spreads its copies of the model over the nodes; vLLM splits one
# big model over them (tensor parallel inside a node, pipeline parallel across nodes).
# vLLM comes with its own Ray, which is newer than the one ExaAI uses, so for vLLM the cluster must be started with vLLM's Ray.

GPUS_PER_NODE="${SLURM_GPUS_ON_NODE:-$(python -m bhaskera.launcher.cluster_profile plan "${SLURM_NNODES:-1}" 2>/dev/null | awk '$3 != "-" {print $3}')}"
if ! [[ "$GPUS_PER_NODE" =~ ^[1-9][0-9]*$ ]]; then
    echo "error: cannot tell how many GPUs each node has: ask Slurm for them (--gres=gpu:N) or set gpus_per_node in the cluster profile" >&2
    exit 2
fi
RAY=ray
RAY_PYTHON=python
if [[ "$ENGINE" == "vllm" ]]; then
    VLLM_PYTHON="$(python -c 'from bhaskera.launcher import serve_vllm; print(serve_vllm.vllm_python() or "")')"
    if [[ -n "$VLLM_PYTHON" ]]; then
        RAY="$(dirname "$VLLM_PYTHON")/ray"
        RAY_PYTHON="$VLLM_PYTHON"
    fi
fi

# Newer Ray versions give every node its own security token, so the nodes could not join one cluster. Inside a job on a private network
# the token is not needed.
export RAY_AUTH_MODE=disabled

nodes=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
head_node="${nodes[0]}"
head_ip=$(srun --nodes=1 --ntasks=1 -w "$head_node" hostname -I | awk '{print $1}')
ray_port=$(( 6379 + SLURM_JOB_ID % 1000 ))
export RAY_ADDRESS="${head_ip}:${ray_port}"
export RAY_TMPDIR="/tmp/ray_${SLURM_JOB_ID}"

# Ray's workers compile small GPU kernels with gcc. Some compute nodes have no C headers, so they use the copy that was
# installed next to the engine (see install-vllm.sh).
export HEADERS_COPY="$(dirname "$RAY")/../c-include"

run_on_node() {
    # Usage: run_on_node <node> <command...>
    local node="$1"
    shift
    srun --nodes=1 --ntasks=1 -w "$node" bash -c '
        if [ ! -f /usr/include/stdlib.h ] && [ -d "$HEADERS_COPY" ]; then
            export CPATH="$HEADERS_COPY${CPATH:+:$CPATH}"
        fi
        exec python -m bhaskera.launcher.shmclean -- "$@"   # frees the /dev/shm files the step leaves, however it ends
    ' _ "$@"
}

RAY_PIDS=()

echo "Starting Ray: head on $head_node, workers on the other $((NODES - 1)) nodes"
run_on_node "$head_node" "$RAY" start --head --node-ip-address="$head_ip" --port="$ray_port" \
    --num-cpus="${SLURM_CPUS_PER_TASK:-8}" --num-gpus="$GPUS_PER_NODE" --include-dashboard=false --block &
RAY_PIDS+=($!)

for node in "${nodes[@]:1}"; do
    run_on_node "$node" "$RAY" start --address="$RAY_ADDRESS" \
        --num-cpus="${SLURM_CPUS_PER_TASK:-8}" --num-gpus="$GPUS_PER_NODE" --block &
    RAY_PIDS+=($!)
done

# Stop Ray when the job ends, whatever the reason.
trap 'kill "${RAY_PIDS[@]}" 2>/dev/null' EXIT

# Wait until every node has joined (at most about ten minutes).
GPUS_WANTED=$(( NODES * GPUS_PER_NODE ))
GPUS_FOUND=0
for attempt in $(seq 1 120); do
    GPUS_FOUND=$("$RAY_PYTHON" -c 'import ray; ray.init(address="'"$RAY_ADDRESS"'", logging_level="ERROR"); print(int(ray.cluster_resources().get("GPU", 0)))' 2>/dev/null || echo 0)
    if (( GPUS_FOUND >= GPUS_WANTED )); then
        break
    fi
    sleep 5
done
echo "=== Ray cluster: $GPUS_FOUND of $GPUS_WANTED GPUs on $NODES nodes ==="

python -m bhaskera.launcher.serve "$@" --nodes "$NODES"
STATUS=$?
echo "=== server stopped, exit code: $STATUS ==="
exit $STATUS
