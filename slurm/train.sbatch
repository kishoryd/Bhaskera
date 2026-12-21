#!/bin/bash
# ExaAI multi-node LoRA / QLoRA / full fine-tuning on a Slurm cluster (GPUs per node from the job).
# This is the launcher used for every benchmark run in the user manual.
#
# Normally started by ./submit.sh, which picks the partition and time limit for you:
#     ./submit.sh recipes/llama-3.3-70b-qlora-ddp.yaml 8 12
# Direct use:
#     sbatch -A <account> --nodes=8 --partition=<gpu partition> --time=12:00:00 train.sbatch <config.yaml>
#
# Needs BHASKERA_DIR = your ExaAI clone (the folder with bhaskera-activate.sh),
# exported in the shell you submit from (submit.sh checks this).
#SBATCH --job-name=bhaskera-train
#SBATCH --ntasks-per-node=1
# The #SBATCH lines below are defaults for submitting this file by hand; ./submit.sh overrides GPUs, CPUs, memory and the
# partition from the cluster profile (slurm/clusters/), so they need no editing on another cluster.
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=48
#SBATCH --exclusive
#SBATCH --mem=170G                     # host RAM per node; the GPU partitions default to only 20 GB
#SBATCH --output=logs/%x_%j.out
#SBATCH --requeue                      # lets the job below put itself back in the queue after a node fault (see autorestart)

set -uo pipefail
CONFIG="${1:?usage: sbatch train.sbatch <config.yaml>}"
: "${BHASKERA_DIR:?export BHASKERA_DIR=/scratch/<project>/<username>/ExaAI before submitting}"

# Compute nodes have no internet: everything is read from /scratch.
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MLFLOW_ALLOW_FILE_STORE=true
source "$BHASKERA_DIR/bhaskera-activate.sh"          # loads CUDA + ExaAI's Python env

# What the nodes offer comes from the cluster profile (slurm/clusters/*.yaml; $BHASKERA_CLUSTER_PROFILE), else from Slurm.
read -r _part _hours PROFILE_GPUS _cpus PROFILE_NET _mem _gres _cons _venv <<< "$(python -m bhaskera.launcher.cluster_profile plan "$SLURM_NNODES" 2>/dev/null || echo '- - - - - - - - -')"
# What Slurm actually gave this job wins over the profile, which may describe another GPU type.
GPUS_PER_NODE="${BHASKERA_GPUS_PER_NODE:-${SLURM_GPUS_ON_NODE:-$([[ "$PROFILE_GPUS" != "-" ]] && echo "$PROFILE_GPUS")}}"
if ! [[ "$GPUS_PER_NODE" =~ ^[1-9][0-9]*$ ]]; then
    echo "error: cannot tell how many GPUs each node has: ask Slurm for them (--gres=gpu:N) or set gpus_per_node in the cluster profile" >&2
    exit 2
fi
if [[ -n "${SLURM_GPUS_ON_NODE:-}" ]] && (( GPUS_PER_NODE > SLURM_GPUS_ON_NODE )); then
    echo "error: BHASKERA_GPUS_PER_NODE=$GPUS_PER_NODE but Slurm gave this job $SLURM_GPUS_ON_NODE GPUs per node" >&2
    exit 2
fi
NET_IF="${BHASKERA_NET_INTERFACE:-$([[ "$PROFILE_NET" != "-" ]] && echo "$PROFILE_NET")}"

# NCCL and Ray talk over the cluster's fast network interface when the profile names it (else they choose one).
export BHASKERA_NET_INTERFACE="$NET_IF"
[[ -n "$NET_IF" ]] && export NCCL_SOCKET_IFNAME="$NET_IF"
export NCCL_DEBUG=WARN NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_TIMEOUT=3600 TORCH_NCCL_BLOCKING_WAIT=1 TORCH_DISTRIBUTED_TIMEOUT=3600
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# DDP / QLoRA: 1 connection keeps gradient all-reduce in order; FSDP / pipeline: 32 lets transfers overlap compute.
if grep -qE '^[[:space:]]*strategy:[[:space:]]*"?ddp' "$CONFIG"; then CDMC=1; else CDMC=32; fi
export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-$CDMC}

# One Ray cluster across all nodes of this job, addressed over the fast network interface when one is named.
nodes=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
if [[ -n "$NET_IF" ]]; then
    head_ip=$(srun --nodes=1 --ntasks=1 -w "${nodes[0]}" ip -4 addr show "$NET_IF" | awk '/inet / {print $2}' | cut -d/ -f1)
else
    head_ip=$(srun --nodes=1 --ntasks=1 -w "${nodes[0]}" hostname -I | awk '{print $1}')
fi
if [[ -z "$head_ip" ]]; then
    echo "=== could not read the network address of ${nodes[0]}${NET_IF:+ (interface $NET_IF)} (Slurm controller unreachable or the interface is down); resubmit ==="
    exit 1
fi
port=$(( 6379 + SLURM_JOB_ID % 1000 ))
export RAY_ADDRESS="${head_ip}:${port}" RAY_TMPDIR="/tmp/ray_${SLURM_JOB_ID}" RAY_raylet_start_wait_time_s=300

# Time-series charts in the Ray Dashboard (optional). Prometheus collects the metrics of every node and Grafana
# draws them inside the dashboard. install-observability.sh installs both; without them the dashboard still
# lists every node and GPU, only the charts are missing. They run on the first node, next to the Ray head.
OBS="${BHASKERA_OBSERVABILITY:-${BHASKERA_HOME:+$BHASKERA_HOME/observability}}"
OBS_PID=""
if [[ -n "$OBS" && -x "$OBS/prometheus/prometheus" && -x "$OBS/grafana/bin/grafana" ]]; then
    # Both listen on the first node only (127.0.0.1), like the Ray Dashboard, so other users of the cluster cannot reach them.
    export RAY_PROMETHEUS_HOST="http://127.0.0.1:9090" RAY_GRAFANA_HOST="http://127.0.0.1:3000" \
           RAY_GRAFANA_IFRAME_HOST="http://grafana-${SLURM_JOB_ID}.localhost:8265"
    (
        metrics="$RAY_TMPDIR/ray/session_latest/metrics"
        for _ in $(seq 1 120); do            # Ray writes its Prometheus and Grafana settings when the head starts
            [[ -f "$metrics/prometheus/prometheus.yml" && -f "$metrics/grafana/grafana.ini" ]] && break
            sleep 5
        done
        if [[ ! -f "$metrics/grafana/grafana.ini" ]]; then
            echo "=== charts: Ray wrote no Prometheus/Grafana settings, skipped ==="
            exit 0
        fi
        "$OBS/prometheus/prometheus" --config.file="$metrics/prometheus/prometheus.yml" \
            --web.listen-address=127.0.0.1:9090 --storage.tsdb.path="$RAY_TMPDIR/prometheus-data" \
            --storage.tsdb.retention.time=3d > "$RAY_TMPDIR/prometheus.log" 2>&1 &
        GF_PATHS_DATA="$RAY_TMPDIR/grafana-data" GF_PATHS_LOGS="$RAY_TMPDIR/grafana-logs" \
        GF_PATHS_PLUGINS="$RAY_TMPDIR/grafana-plugins" GF_SERVER_HTTP_ADDR=127.0.0.1 GF_SERVER_HTTP_PORT=3000 \
        GF_ANALYTICS_REPORTING_ENABLED=false GF_ANALYTICS_CHECK_FOR_UPDATES=false \
            "$OBS/grafana/bin/grafana" server --homepath "$OBS/grafana" --config "$metrics/grafana/grafana.ini" \
            > "$RAY_TMPDIR/grafana.log" 2>&1 &
        echo "=== charts: Prometheus and Grafana started on $(hostname) ==="
        wait
    ) &
    OBS_PID=$!
    trap '[[ -n "$OBS_PID" ]] && { pkill -P "$OBS_PID" 2>/dev/null; kill "$OBS_PID" 2>/dev/null; }' EXIT
else
    echo "=== charts: Prometheus/Grafana not installed (see install-observability.sh); the Ray Dashboard still lists every node ==="
fi
WORKERS=$(( SLURM_NNODES * GPUS_PER_NODE ))

# When each stage happened, for the dashboard's Timeline tab (the trainer adds its own stages to the same file).
export BHASKERA_TIMELINE="${SLURM_SUBMIT_DIR:-.}/logs/timeline_${SLURM_JOB_ID}.tsv"
tl() { printf '%s\t%s\t%s\n' "$(date +%s.%N | cut -c1-12)" "$1" "${2:-}" >> "$BHASKERA_TIMELINE" 2>/dev/null || true; }
tl started "$SLURM_NNODES node(s): $SLURM_JOB_NODELIST"
echo "=== bhaskera: job $SLURM_JOB_ID, $SLURM_NNODES nodes, $WORKERS GPUs, config $CONFIG ==="
echo "=== bhaskera: $(git -C "$BHASKERA_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown) in $BHASKERA_DIR ==="

# Check every node first (a few seconds): a faulty node is named now instead of failing the job later, and
# it is remembered, so the next job of yours keeps away from it. BHASKERA_NODECHECK=0 skips this.
NODEMAP="${SLURM_SUBMIT_DIR:-.}/logs/nodes_${SLURM_JOB_ID}.json"
if [[ "${BHASKERA_NODECHECK:-1}" != "0" ]]; then
    tl node-check "checking every node"
    CHECK="$(timeout 300 srun --nodes="$SLURM_NNODES" --ntasks="$SLURM_NNODES" --ntasks-per-node=1 \
             python -m bhaskera.launcher.nodecheck check --gpus "$GPUS_PER_NODE" --config "$CONFIG" 2>&1)"
    SUMMARY="$(echo "$CHECK" | python -m bhaskera.launcher.nodecheck summarize --nodes "$SLURM_NNODES" --save-map "$NODEMAP")"
    NC_RC=$?
    echo "$SUMMARY"
    if [[ $NC_RC -eq 0 ]]; then tl node-check-ok "all nodes healthy"; else tl node-check-failed "$(echo "$SUMMARY" | grep -m1 -E 'PROBLEM|needs a change' | sed 's/^ *//')"; fi
    if [[ $NC_RC -eq 4 ]]; then
        echo "=== stopped before training: the recipe or the install needs a change (see above); resubmitting alone would not help ==="
        exit 4
    elif [[ $NC_RC -ne 0 ]]; then
        echo "=== stopped before training: resubmit the job (the faulty nodes are now skipped) ==="
        exit 3
    fi
fi

tl ray "starting Ray on every node, then the training"
# After "Training finished", Ray prints its shutdown messages from every node (on many nodes, megabytes of agent command lines).
# They do not mean the job failed (the exit code below does), so they are left out, as are the other nodes' "Terminated with signal 15"
# tracebacks and "Failed to start Ray" when the head stops them; anything Ray reports before that point is kept.
srun --nodes="$SLURM_NNODES" --ntasks="$SLURM_NNODES" \
    python -m bhaskera.launcher.shmclean -- ray symmetric-run --address "$RAY_ADDRESS" --min-nodes "$SLURM_NNODES" \
        --num-cpus="$SLURM_CPUS_PER_TASK" --num-gpus="$GPUS_PER_NODE" \
        -- \
        python -m bhaskera.launcher.train --config "$CONFIG" --num-workers "$WORKERS" --no-dashboard 2>&1 \
    | awk '/Training finished/ {done=1} !(done && (/scripts\.py:[0-9]+ -- |\(raylet\)|\[state-dump\]/ || /^[[:space:]]*(""|$)/ || /^=+$|^Terminated with signal|^Traceback \(most recent call last\)|^[[:space:]]+[^[:space:]]|^Failed to start Ray: /)) {print; fflush()}'
RC=${PIPESTATUS[0]}
echo "=== training exit code: $RC ==="
tl ended "training exit code $RC"
if [[ $RC -ne 0 ]]; then                       # say in plain words what went wrong, and on which node
    JOBLOG="$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/.*StdOut=//p' | head -1)"
    [[ -n "$JOBLOG" ]] && python -m bhaskera.launcher.diagnose "$JOBLOG" ${NODEMAP:+--map "$NODEMAP"} || true
    # A fault of a node (a GPU error, the network, a node failure) puts the job back in the queue: it starts again on other nodes and continues
    # from its newest checkpoint. Other causes (memory, disk, the recipe) are not restarted. BHASKERA_AUTO_RESTART=0 turns this off.
    if [[ -n "$JOBLOG" && "${BHASKERA_AUTO_RESTART:-1}" != "0" ]]; then
        read -r _action _exclude <<< "$(python -m bhaskera.launcher.autorestart decide --log "$JOBLOG" --config "$CONFIG" --job "$SLURM_JOB_ID" \
                                         ${NODEMAP:+--map "$NODEMAP"} || echo 'stop -')"
        [[ "${_exclude:--}" == "-" ]] && _exclude=""
        if [[ "${_action:-stop}" == "requeue" ]]; then
            # Submit the job again with the same options, away from the faulty nodes (it continues from its newest checkpoint). If that is not
            # possible, put this job back in the queue instead (Slurm then cannot be told to avoid the nodes).
            if NEWJOB="$(python -m bhaskera.launcher.autorestart resubmit --job "$SLURM_JOB_ID" --exclude "${_exclude:--}" 2>&1)" && [[ "$NEWJOB" =~ ^[0-9]+$ ]]; then
                echo "=== restarted as job $NEWJOB${_exclude:+, away from $_exclude}; it continues from its last checkpoint ==="
                tl restarted "as job $NEWJOB${_exclude:+, away from $_exclude}"
            else
                echo "=== could not resubmit ($NEWJOB); trying to put this job back in the queue ==="
                trap '' TERM HUP
                if scontrol requeue "$SLURM_JOB_ID" 2>/dev/null; then
                    echo "=== job $SLURM_JOB_ID put back in the queue; it continues from its last checkpoint ==="
                    sleep 30
                else
                    echo "=== could not requeue either; resume it with: ./submit.sh resume --run <run id> ==="
                fi
            fi
        fi
    elif [[ "${BHASKERA_AUTO_RESTART:-1}" == "0" ]]; then
        echo "=== auto restart is off (BHASKERA_AUTO_RESTART=0): not restarted; resume it with: ./submit.sh resume --run <run id> ==="
    fi
fi
exit $RC
