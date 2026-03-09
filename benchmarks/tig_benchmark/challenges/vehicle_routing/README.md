# Vehicle Routing Problem with Time Windows (VRPTW) — TIG Challenge

Evolve a Rust solver for the Vehicle Routing Problem with Time Windows.
Plan routes for vehicles from a depot to visit all customer nodes exactly once,
minimizing total distance while respecting time windows and vehicle capacity.

## Setup

```bash
cd benchmarks/tig_benchmark

# Clone tig-challenges as a sibling repo and generate datasets (done automatically by run.sh)
# tig-challenges will be cloned at ../../../tig-challenges (sibling of the skydiscover repo)
bash run.sh vehicle_routing
```

## Run

```bash
# From the tig_benchmark directory
export OPENAI_API_KEY="your-key"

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
