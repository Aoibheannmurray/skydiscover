# Vehicle Routing Problem with Time Windows (VRPTW) — TIG Challenge

Evolve a Rust solver for the Vehicle Routing Problem with Time Windows.
Plan routes for vehicles from a depot to visit all customer nodes exactly once,
minimizing total distance while respecting time windows and vehicle capacity.

## Setup

```bash
cd benchmarks/tig_challenges

# Initialize the challenge (downloads challenge code into algo-runner)
python tig.py init_challenge vehicle_routing --force

# Verify the algo-runner builds
cd algo-runner && cargo build --release && cd ..
```

## Run

```bash
# From the tig_challenges directory
export OPENAI_API_KEY="your-key"
export TIG_EVOLVE_ROOT="$(pwd)"

skydiscover-run \
  challenges/vehicle_routing/initial_program.rs \
  challenges/vehicle_routing/evaluator.py \
  -c challenges/vehicle_routing/config.yaml

# Or use the convenience script
bash run.sh vehicle_routing
```

## Evaluation

- **Track**: `n_nodes=600` (600 nodes including depot)
- **Seeds**: 50 test instances
- **Metric**: `combined_score` = performance relative to baseline
- **No cascade**: single-stage evaluation
