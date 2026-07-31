# Flexible Job Shop Scheduling (FJSP) — TIG Challenge

Evolve a Rust solver for the Flexible Job Shop Scheduling Problem. Jobs have
fixed operation sequences and each operation can run on multiple eligible
machines. The objective is to minimize makespan.

## Setup

```bash
cd benchmarks/tig_benchmark

# Clone tig-challenges as a sibling repo and generate datasets (done automatically by run.sh)
# tig-challenges will be cloned at ../../../tig-challenges (sibling of the skydiscover repo)
bash run.sh job_scheduling
```

## Run

```bash
# From the tig_benchmark directory
export OPENAI_API_KEY="your-key"

skydiscover-run \
  challenges/job_shop_scheduling/initial_program.rs \
  challenges/job_shop_scheduling/evaluator.py \
  -c challenges/job_shop_scheduling/config_evox.yaml

# Or use the convenience script
bash run.sh job_scheduling
```

## Evaluation

- **Track**: `n=50,s=flow_shop` (50 jobs, flow shop scenario)
- **Seeds**: 50 test instances
- **Metric**: `combined_score` = quality relative to greedy baseline
- **Cascade**: 3-stage evaluation (compile → 5 seeds → 50 seeds)
