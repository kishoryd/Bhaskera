#!/bin/bash
# Chat server for a fine-tuned model.
#     ./submit.sh serve --run <run id>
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

AUTO_RESTART=0
for a in "$@"; do [[ "$a" == "--auto-restart" ]] && AUTO_RESTART=1; done

finish() {      # <exit code>: say how it ended, and with --auto-restart start the server again after a crash
    local status="$1" state left log action exclude new
    echo "=== server stopped, exit code: $status ==="
    if (( status != 0 && AUTO_RESTART )); then
        sleep 3
        state="$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/.*JobState=\([A-Z_]*\).*/\1/p' | head -1)"
        if [[ "$state" == "RUNNING" ]]; then        # not cancelled and not out of time
            log="$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/.*StdOut=//p' | head -1)"
            left="$(squeue -h -j "$SLURM_JOB_ID" -o %L)"
            read -r action exclude <<< "$(python -m bhaskera.launcher.autorestart decide --serve --log "$log" --job "$SLURM_JOB_ID" || echo 'stop -')"
            if [[ "$action" == "requeue" ]]; then
                if new="$(python -m bhaskera.launcher.autorestart resubmit --job "$SLURM_JOB_ID" --exclude "${exclude:--}" --time "$left" 2>&1)" && [[ "$new" =~ ^[0-9]+$ ]]; then
                    echo "=== started again as job $new, for the $left that were left ==="
                else
                    echo "=== could not start it again: $new ==="
                fi
            fi
        fi
    fi
    exit "$status"
}

echo "=== bhaskera serve: job $SLURM_JOB_ID on $(hostname): $* ==="

ENGINE=ray
[[ " $* " == *" --share "* ]] && ENGINE=vllm
for ((i = 1; i <= $#; i++)); do
    if [[ "${!i}" == "--engine" ]]; then
        j=$((i + 1))
        ENGINE="${!j}"
    fi
done
NODES="${SLURM_NNODES:-1}"

if (( NODES == 1 )); then
    python -m bhaskera.launcher.serve "$@"
    finish $?
fi

if [[ "$ENGINE" == "sglang" ]]; then
    srun --nodes="$NODES" --ntasks="$NODES" --ntasks-per-node=1 python -m bhaskera.launcher.serve "$@" --nodes "$NODES"
    finish $?
fi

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

export RAY_AUTH_MODE=disabled

nodes=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
head_node="${nodes[0]}"
head_ip=$(srun --nodes=1 --ntasks=1 -w "$head_node" hostname -I | awk '{print $1}')
ray_port=$(( 6379 + SLURM_JOB_ID % 1000 ))
export RAY_ADDRESS="${head_ip}:${ray_port}"
export RAY_TMPDIR="/tmp/ray_${SLURM_JOB_ID}"

export HEADERS_COPY="$(dirname "$RAY")/../c-include"

run_on_node() {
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

trap 'kill "${RAY_PIDS[@]}" 2>/dev/null' EXIT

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
finish $?
