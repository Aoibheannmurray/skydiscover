# Branch: `dans/code_opt` — QKP Speed Optimisation with Hill-Climber

## What This Branch Does

Hacks AdaEvolve into a **single-program hill-climber** optimising the speed of a
Quadratic Knapsack (QKP) solver across 5 problem tracks. The LLM sees its full
rejected-attempt history and per-track runtime metrics each iteration.

## Optimisation Goal

`combined_score = -(average elapsed seconds, across all 5 tracks × 25 seeds)`

Higher is better (less negative = faster algorithm). Quality (avg BTB vs tabu-search
baseline) is a **hard constraint** per track — a mutation that makes quality worse
or time worse in any track is rejected before it can replace the parent.

## Tracks Evaluated

| Track | n | Budget | Items selected |
|-------|---|--------|----------------|
| n_items=1000,budget=5  | 1000 | 5%  | ~50   |
| n_items=1000,budget=10 | 1000 | 10% | ~100  |
| n_items=1000,budget=25 | 1000 | 25% | ~250  |
| n_items=5000,budget=10 | 5000 | 10% | ~500  |
| n_items=5000,budget=25 | 5000 | 25% | ~1250 |

## Evaluation Cascade

**Stage 1 — compile check** (`evaluate_stage1`)
- Builds `algo-runner` with the candidate code.
- Returns `FAILURE_SCORE` on failure; compile errors are sent back to the LLM as
  a retryable error (up to 2 retries).
- Returns placeholder score `0.0` on success — no point measuring performance here.

**Stage 2 — multi-track evaluation** (`evaluate_stage2`)

*Phase 1: 5 seeds per track (25 total, fixed seeds 0–4)*
- Fail immediately if any seed produces no solution.
- Compare per-track averages against parent:
  - `quality_{track}` must be ≥ parent (no regression)
  - `time_{track}` must be ≤ parent (no slowdown)
- If any track fails the gate → return `FAILURE_SCORE` (program rejected).

*Phase 2: 20 more seeds per track (seeds 5–24)*
- Only runs if phase 1 passes.
- Final result computed from all 25 seeds × 5 tracks = 125 seeds total.

The same seeds are used every iteration (deterministic comparisons).

## Archive / Acceptance

Hill-climber mode (`population_size: 1`, `num_islands: 1`):
- A child replaces the parent only if `combined_score` is strictly higher.
- The parent-gate in stage 2 ensures quality/time never regress in any track,
  even if the aggregate combined_score would have improved.
- The **initial program must be evaluated upfront** before the first LLM iteration
  so the archive is never empty and the first mutation has a real baseline to beat.

## Metrics in the LLM Prompt

The parent program's metrics shown each iteration:

```
combined_score       — -avg_seconds (higher = faster)
quality_1000_5       — avg BTB quality, track 1000/5
time_1000_5          — avg elapsed seconds, track 1000/5
quality_1000_10      — ...
time_1000_10
quality_1000_25, time_1000_25
quality_5000_10, time_5000_10
quality_5000_25, time_5000_25
```

## Runtime Profile in Prompt

CPU usage from **seed 0 of each track** (collected during phase 1, no extra wall-clock
cost). Only functions with ≥0.5% CPU are shown, labelled by track. No solution
timeline (hidden; may be added back later).

## Key Config (`config_adaevolve.yaml`)

```yaml
population_size: 1
num_islands: 1
num_previous_attempts: 2   # show last 2 rejected attempts in prompt
save_prompts_as_txt: true
cascade_evaluation: true
cascade_thresholds: [0, 0]
evaluator timeout: 7200    # 5 tracks × 25 seeds × 30s + overhead
```

## Code Changes on This Branch

| File | Change |
|------|--------|
| `skydiscover/config.py` | Added `num_previous_attempts` to `ContextBuilderConfig`; added `save_prompts_as_txt` to `DatabaseConfig` |
| `skydiscover/context_builder/default/builder.py` | Pass `num_previous_attempts` through to `_format_previous_attempts` |
| `skydiscover/context_builder/adaevolve/builder.py` | Simplified `## RUNTIME PROFILE` header (removed JSSP-specific text) |
| `skydiscover/context_builder/adaevolve/templates/diff_user_message.txt` | Restructured: metrics under `# Current Solution`; task line clarified "(higher = faster)" |
| `skydiscover/search/adaevolve/controller.py` | Compile failures retried with stderr; calls `set_parent_metrics()` on evaluator module before each evaluation |
| `skydiscover/search/utils/checkpoint_manager.py` | Added prompt `.txt` file saving on checkpoint |
| `challenges/quadratic_knapsack/evaluator.py` | Full rewrite: 5-track multi-phase cascade, per-track metrics, parent gate, CPU profiling per track |
| `challenges/quadratic_knapsack/config_adaevolve.yaml` | Updated system message: all 5 tracks, new scoring definition, hard constraints, removed target score |

## Limitations / Known Quirks

- When a mutation is rejected by the parent gate (quality/time regression), it gets
  `FAILURE_SCORE = -1,000,000` in the archive. The LLM sees it as a rejected attempt
  with a catastrophic score — not ideal but functional for now.
- `num_previous_attempts: 2` shows 2 previously accepted programs in the prompt.
  Rejected attempts are shown separately via `## ATTEMPT HISTORY`.
- With `population_size: 1` and `num_islands: 1`, all diversity/UCB/migration
  machinery is present but effectively idle.
- Rejected-attempt diffs in the prompt are truncated to 12 lines per block.
