# Quadratic Knapsack Problem (QKP) — TIG Challenge

Evolve a Rust solver for the Quadratic Knapsack Problem. Select items to
maximize pairwise interaction values subject to a weight capacity constraint.
Linear values are zero; all profit comes from pairwise synergies.

## Setup

```bash
cd benchmarks/tig_challenges

# Initialize the challenge (downloads challenge code into algo-runner)
python tig.py init_challenge knapsack --force

# Verify the algo-runner builds
cd algo-runner && cargo build --release && cd ..
```

## Run

```bash
# From the tig_challenges directory
export OPENAI_API_KEY="your-key"
export TIG_EVOLVE_ROOT="$(pwd)"

skydiscover-run \
  challenges/quadratic_knapsack/initial_program.rs \
  challenges/quadratic_knapsack/evaluator.py \
  -c challenges/quadratic_knapsack/config.yaml

# Or use the convenience script
bash run.sh knapsack
```

## Evaluation

- **Track**: `n_items=1000,budget=25` (1000 items, budget fraction 0.25)
- **Seeds**: 50 test instances
- **Metric**: `combined_score` = performance relative to baseline
- **No cascade**: single-stage evaluation
