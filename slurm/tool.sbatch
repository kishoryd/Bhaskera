#!/bin/bash
# Run an ExaAI file tool as a CPU job.
#     ./submit.sh tool export merge --run <run id> --out <folder>
#     ./submit.sh tool data_tools clean <input> <output.jsonl> [--mask-pii]
#SBATCH --job-name=bhaskera-tool
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00                # the default (CPU) partition allows at most one hour; submit.sh lets you ask for less
#SBATCH --output=logs/%x_%j.out

set -uo pipefail

if [[ -z "${BHASKERA_DIR:-}" ]]; then
    echo "BHASKERA_DIR is not set. Load the module (module load bhaskera) and submit again."
    exit 1
fi
source "$BHASKERA_DIR/bhaskera-activate.sh"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

TOOL="${1:-}"
shift

if [[ "$TOOL" != "export" && "$TOOL" != "data_tools" ]]; then
    echo "Unknown tool '$TOOL'. Use: export or data_tools."
    exit 1
fi

echo "Running: $TOOL $*"
python -m "bhaskera.launcher.$TOOL" "$@"
STATUS=$?

echo "=== tool exit code: $STATUS ==="
