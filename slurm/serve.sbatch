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
ENGINE=ray
for ((i = 1; i <= $#; i++)); do if [[ "${!i}" == "--engine" ]]; then j=$((i + 1)); ENGINE="${!j}"; fi; done
N="${SLURM_NNODES:-1}"
if (( N > 1 )) && [[ "$ENGINE" == "sglang" ]]; then
    # SGLang starts one process per node by itself (--nnodes / --node-rank); the first node also runs the chat server.
    srun --nodes="$N" --ntasks="$N" --ntasks-per-node=1 python -m bhaskera.launcher.serve "$@" --nodes "$N"
    RC=$?
elif (( N > 1 )); then
    # Ray over all the nodes of the job: Ray Serve spreads its copies over them, vLLM splits one model over them (tensor parallel inside a node,
    # pipeline parallel across nodes). vLLM brings its own Ray, so the cluster is started with that one.
    GPUS="${SLURM_GPUS_ON_NODE:-2}"
    RAYBIN=ray
    RAYPY=python
    if [[ "$ENGINE" == "vllm" ]]; then
        RAYBIN="$(python -c 'import os; from bhaskera.launcher import serve_vllm as v; p = v.vllm_python(); print(os.path.join(os.path.dirname(p), "ray") if p else "ray")')"
        RAYPY="$(dirname "$RAYBIN")/python"                # the probe below must be the same Ray version as the cluster (the vLLM environment's is newer than ExaAI's)
        [[ -x "$RAYPY" ]] || RAYPY=python
    fi
    nodes=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
    head_ip=$(srun --nodes=1 --ntasks=1 -w "${nodes[0]}" hostname -I | awk '{print $1}')
    port=$(( 6379 + SLURM_JOB_ID % 1000 ))
    export RAY_ADDRESS="${head_ip}:${port}" RAY_TMPDIR="/tmp/ray_${SLURM_JOB_ID}"
    export RAY_AUTH_MODE=disabled          # newer Ray (the vLLM environment) makes every node create its own token, so the nodes cannot join one cluster
    PIDS=()
    # Ray's worker processes compile Triton kernels with gcc, so they need the C headers too: on a node without /usr/include, use the copy next to the engine's Python.
    export CINC="$(dirname "$RAYBIN")/../c-include"
    rayrun() { local n="$1"; shift; srun --nodes=1 --ntasks=1 -w "$n" bash -c 'if [ ! -f /usr/include/stdlib.h ] && [ -d "$CINC" ]; then export CPATH="$CINC${CPATH:+:$CPATH}"; fi; exec "$@"' _ "$@"; }
    rayrun "${nodes[0]}" "$RAYBIN" start --head --node-ip-address="$head_ip" --port="$port" --num-cpus="${SLURM_CPUS_PER_TASK:-8}" --num-gpus="$GPUS" --include-dashboard=false --block &
    PIDS+=($!)
    for n in "${nodes[@]:1}"; do
        rayrun "$n" "$RAYBIN" start --address="$RAY_ADDRESS" --num-cpus="${SLURM_CPUS_PER_TASK:-8}" --num-gpus="$GPUS" --block &
        PIDS+=($!)
    done
    trap 'kill "${PIDS[@]}" 2>/dev/null' EXIT
    for _ in $(seq 1 120); do                                   # wait until every node has joined
        have=$("$RAYPY" -c 'import ray; ray.init(address="'"$RAY_ADDRESS"'", logging_level="ERROR"); print(int(ray.cluster_resources().get("GPU", 0)))' 2>/dev/null || echo 0)
        (( have >= N * GPUS )) && break
        sleep 5
    done
    echo "=== Ray cluster: ${have:-0} of $((N * GPUS)) GPUs on $N nodes ==="
    python -m bhaskera.launcher.serve "$@" --nodes "$N"
    RC=$?
else
    python -m bhaskera.launcher.serve "$@"
    RC=$?
fi
echo "=== server stopped, exit code: $RC ==="
exit $RC
