#!/bin/bash
# Usage (from skydiscover repo root):
#   bash benchmarks/tig_challenges/run.sh [challenge] [resume]
# Or from this directory:
#   bash run.sh [challenge] [resume]
# Examples:
#   bash benchmarks/tig_challenges/run.sh knapsack
#   bash run.sh job_scheduling latest
#   bash run.sh job_scheduling /path/to/output/checkpoints/checkpoint_100
# Resume: pass "latest" to use the newest checkpoint, or the full path to a checkpoint dir.

set -e

# --- Parse command line arguments ---
CHALLENGE="${1:-knapsack}"
RESUME_FROM_CHECKPOINT="${2:-}"
# Map TIG challenge name to challenge subdirectory
case "${CHALLENGE}" in
  knapsack)           CHALLENGE_SUBDIR="quadratic_knapsack" ;;
  satisfiability)     CHALLENGE_SUBDIR="boolean_satisfiability" ;;
  vehicle_routing)    CHALLENGE_SUBDIR="vehicle_routing" ;;
  job_scheduling)     CHALLENGE_SUBDIR="job_shop_scheduling" ;;
  *)                  CHALLENGE_SUBDIR="${CHALLENGE}" ;;
esac

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCHMARK_ROOT="${SCRIPT_DIR}"
SKYDISCOVER_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

echo "=== SkyDiscover TIG Challenges ==="
echo "Challenge: ${CHALLENGE} (${CHALLENGE_SUBDIR})"
echo "Benchmark root: ${BENCHMARK_ROOT}"
echo "SkyDiscover root: ${SKYDISCOVER_ROOT}"

# --- Step 1: Check skydiscover is installed ---
if ! python3 -c "import skydiscover" 2>/dev/null; then
    echo ""
    echo ">>> Installing skydiscover..."
    pip install -e "${SKYDISCOVER_ROOT}"
else
    echo ""
    echo ">>> skydiscover already installed"
fi

# --- Step 2: Set API credentials ---
if [ -z "${OPENAI_API_KEY}" ]; then
    echo ""
    echo ">>> OPENAI_API_KEY not set. You can set it with:"
    echo "    export OPENAI_API_KEY='your-api-key'"
    echo ""
    echo "Using placeholder - update before running experiments!"
    export OPENAI_API_KEY="${OPENAI_API_KEY:-placeholder_key}"
fi

echo ""
echo ">>> API Configuration:"
echo "    OPENAI_API_KEY: ${OPENAI_API_KEY:0:10}... (truncated)"

# --- Step 3: Initialize the challenge ---
echo ""
echo ">>> Initializing ${CHALLENGE} challenge..."
cd "${BENCHMARK_ROOT}"
# python3 tig.py init_challenge "${CHALLENGE}" --force

# --- Step 4: Run skydiscover ---
echo ""
echo ">>> Running skydiscover for ${CHALLENGE}..."

export TIG_EVOLVE_ROOT="${BENCHMARK_ROOT}"

OUTPUT_DIR="${BENCHMARK_ROOT}/challenges/${CHALLENGE_SUBDIR}/skydiscover_output"
CHECKPOINT_ARGS=""
if [ -n "${RESUME_FROM_CHECKPOINT}" ]; then
    if [ "${RESUME_FROM_CHECKPOINT}" = "latest" ]; then
        CP_DIR="${OUTPUT_DIR}/checkpoints"
        if [ -d "${CP_DIR}" ]; then
            LATEST=$(ls -d "${CP_DIR}"/checkpoint_* 2>/dev/null | sort -t_ -k2 -n | tail -1)
            if [ -n "${LATEST}" ]; then
                RESUME_FROM_CHECKPOINT="${LATEST}"
            fi
        fi
    fi
    if [ -d "${RESUME_FROM_CHECKPOINT}" ]; then
        echo ">>> Resuming from checkpoint: ${RESUME_FROM_CHECKPOINT}"
        CHECKPOINT_ARGS="--output ${OUTPUT_DIR} --checkpoint ${RESUME_FROM_CHECKPOINT}"
    else
        echo ">>> Checkpoint not found: ${RESUME_FROM_CHECKPOINT}; starting from scratch"
    fi
fi

skydiscover-run \
    "challenges/${CHALLENGE_SUBDIR}/initial_program.rs" \
    "challenges/${CHALLENGE_SUBDIR}/evaluator.py" \
    -c "challenges/${CHALLENGE_SUBDIR}/config.yaml" \
    ${CHECKPOINT_ARGS}
