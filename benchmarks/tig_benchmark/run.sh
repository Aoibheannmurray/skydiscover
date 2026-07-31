#!/bin/bash
# Usage (from skydiscover repo root):
#   bash benchmarks/tig_benchmark/run.sh [challenge] [resume]
# Or from this directory:
#   bash run.sh [challenge] [resume]
# Examples:
#   bash benchmarks/tig_benchmark/run.sh knapsack
#   bash run.sh job_scheduling latest
#   bash run.sh job_scheduling /path/to/output/checkpoints/checkpoint_100
# Resume: pass "latest" to use the newest checkpoint, or the full path to a checkpoint dir.

set -e

# --- Parse command line arguments ---
CHALLENGE="${1:-knapsack}"
RESUME_FROM_CHECKPOINT="${2:-}"

# Map user-facing challenge name to subdir and tig-challenges names
case "${CHALLENGE}" in
  knapsack)           CHALLENGE_SUBDIR="quadratic_knapsack";    TIG_CHALLENGE="knapsack";        TIG_TRACK="n_items=1000,budget=25" ;;
  satisfiability)     CHALLENGE_SUBDIR="boolean_satisfiability"; TIG_CHALLENGE="satisfiability";  TIG_TRACK="n_vars=100000,ratio=4150" ;;
  vehicle_routing)    CHALLENGE_SUBDIR="vehicle_routing";        TIG_CHALLENGE="vehicle_routing"; TIG_TRACK="n_nodes=600" ;;
  job_scheduling)     CHALLENGE_SUBDIR="job_shop_scheduling";    TIG_CHALLENGE="job_scheduling";  TIG_TRACK="n=50,s=flow_shop" ;;
  *)                  CHALLENGE_SUBDIR="${CHALLENGE}";            TIG_CHALLENGE="${CHALLENGE}";    TIG_TRACK="" ;;
esac

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCHMARK_ROOT="${SCRIPT_DIR}"
SKYDISCOVER_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REPO_PARENT="$(cd "${SKYDISCOVER_ROOT}/.." && pwd)"
TIG_CHALLENGES_DIR="${REPO_PARENT}/tig-challenges"
NUM_INSTANCES=50

echo "=== SkyDiscover TIG Benchmark ==="
echo "Challenge: ${CHALLENGE} (${CHALLENGE_SUBDIR})"
echo "TIG challenge: ${TIG_CHALLENGE}, track: ${TIG_TRACK}"
echo "Benchmark root: ${BENCHMARK_ROOT}"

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

# --- Step 3: Clone tig-challenges if not present ---
# Cloned as a sibling repo alongside skydiscover at: ${REPO_PARENT}/tig-challenges
echo ""
if [ ! -d "${TIG_CHALLENGES_DIR}" ]; then
    echo ">>> Cloning tig-challenges as sibling repo at ${TIG_CHALLENGES_DIR}..."
    git clone --depth=1 https://github.com/tig-foundation/tig-challenges.git "${TIG_CHALLENGES_DIR}"
else
    echo ">>> tig-challenges already present at ${TIG_CHALLENGES_DIR}"
fi

# --- Step 4: Build tig_evaluator (needed for all challenges) ---
echo ""
if [ ! -f "${TIG_CHALLENGES_DIR}/target/release/tig_evaluator" ]; then
    echo ">>> Building tig_evaluator..."
    (cd "${TIG_CHALLENGES_DIR}" && cargo build -r --bin tig_evaluator --features evaluator)
else
    echo ">>> tig_evaluator already built"
fi

# --- Step 5: Generate datasets for the challenge ---
if [ -n "${TIG_TRACK}" ]; then
    DATASET_DIR="${TIG_CHALLENGES_DIR}/datasets/${TIG_CHALLENGE}/train/${TIG_TRACK}"
    echo ""
    if [ ! -d "${DATASET_DIR}" ] || [ -z "$(ls -A "${DATASET_DIR}" 2>/dev/null)" ]; then
        echo ">>> Building tig_generator..."
        (cd "${TIG_CHALLENGES_DIR}" && cargo build -r --bin tig_generator --features generator)
        echo ">>> Generating ${NUM_INSTANCES} instances for ${TIG_CHALLENGE}/${TIG_TRACK}..."
        (cd "${TIG_CHALLENGES_DIR}" && ./target/release/tig_generator \
            "${TIG_CHALLENGE}" \
            "${TIG_TRACK}" \
            --seed train \
            -n "${NUM_INSTANCES}" \
            -o "datasets/${TIG_CHALLENGE}/train/${TIG_TRACK}")
        echo ">>> Datasets generated at ${DATASET_DIR}"
    else
        echo ">>> Datasets already exist at ${DATASET_DIR}"
    fi
fi

# --- Step 6: Run skydiscover ---
echo ""
echo ">>> Running skydiscover for ${CHALLENGE}..."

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

cd "${BENCHMARK_ROOT}"
skydiscover-run \
    "challenges/${CHALLENGE_SUBDIR}/initial_program.rs" \
    "challenges/${CHALLENGE_SUBDIR}/evaluator.py" \
    -c "challenges/${CHALLENGE_SUBDIR}/config.yaml" \
    ${CHECKPOINT_ARGS}
