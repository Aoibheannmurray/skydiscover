# Boolean Satisfiability (3-SAT) -- TIG Challenge

Evolve a Rust solver for 3-SAT problems. Given a Boolean formula in 3-CNF,
find an assignment of truth values to the variables that satisfies all clauses.
The baseline uses WalkSAT with random/greedy flip selection.

## Setup

```bash
cd benchmarks/tig_challenges

# Initialize the challenge (downloads challenge code into algo-runner)
python tig.py init_challenge satisfiability --force

# Verify the algo-runner builds
cd algo-runner && cargo build --release && cd ..
```

## Run

```bash
# From the tig_challenges directory
export OPENAI_API_KEY="your-key"
export TIG_EVOLVE_ROOT="$(pwd)"

skydiscover-run \
  challenges/boolean_satisfiability/initial_program.rs \
  challenges/boolean_satisfiability/evaluator.py \
  -c challenges/boolean_satisfiability/config.yaml

# Or use the convenience script
bash run.sh satisfiability
```

## Evaluation

- **Track**: `n_vars=500,ratio=4200` (500 variables, clause/variable ratio 4.2)
- **Seeds**: 10 test instances
- **Metric**: `combined_score` = 0.5 * performance + 0.5 * speed (when all solved)
- **No cascade**: single-stage evaluation
