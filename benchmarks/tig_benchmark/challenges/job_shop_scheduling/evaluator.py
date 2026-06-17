import json
import os
import subprocess
import tempfile
import logging
from typing import List, Dict, Tuple, Optional
import sys

_EXAMPLE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, _EXAMPLE_ROOT)
from skydiscover.evaluation.evaluation_result import EvaluationResult

logger = logging.getLogger("benchmarks.tig_benchmark.job_shop_scheduling.evaluator")

NUM_SEEDS = 8
TRACK_ID = "n=50,s=flow_shop"
TIMEOUT = 60
BUILD_TIMEOUT = 100

CASCADE_STAGE2_SEEDS = 3
CASCADE_STAGE3_SEEDS = NUM_SEEDS
CASCADE_STAGE2_SCORE_THRESHOLD = 0.0099

# Seed used for profiling; must be the first seed evaluated so profiling
# data is collected during the normal cascade evaluation, not an extra run.
PROFILE_SEED = 0

FAILURE_SCORE = -1_000_000.0

_stage_cache: Dict = {}


def build_algorithm_code(program_path: str, tig_evolve_dir: str) -> Tuple[bool, str]:
    abs_program_path = os.path.abspath(program_path)

    with open(abs_program_path, "r") as src:
        content = src.read()

    algo_path = os.path.join(tig_evolve_dir, "algo-runner/src/algorithm/mod.rs")
    with open(algo_path, "w") as f:
        f.write(content)

    try:
        result = subprocess.run(
            ["cargo", "build", "--release"],
            cwd=os.path.join(tig_evolve_dir, "algo-runner"),
            capture_output=True,
            text=True,
            timeout=BUILD_TIMEOUT,
        )
        return (result.returncode == 0, result.stderr)
    except subprocess.TimeoutExpired:
        return (False, f"Build timeout ({BUILD_TIMEOUT}s exceeded)")
    except Exception as e:
        return (False, str(e))


def run_seed(
    seed: int,
    runner_dir: str,
    profile_dir: Optional[str] = None,
) -> Tuple[Optional[float], Optional[float]]:
    """Run a single seed and return (quality, time_seconds).

    If the algorithm exceeds TIMEOUT but called save_solution before timing out,
    the saved solution is evaluated and the full TIMEOUT is recorded as the elapsed time.

    When profile_dir is provided the binary is also given --solution-log,
    --profile-output, and --profile-time TIMEOUT flags so that profiling data
    is collected during this run at no extra wall-clock cost.  The binary
    self-terminates cleanly after TIMEOUT seconds in that case.
    """
    with tempfile.NamedTemporaryFile(suffix=".solution") as solution_file:
        solve_cmd = [
            "target/release/algo-runner",
            "solve",
            TRACK_ID,
            str(seed),
            solution_file.name,
        ]

        # When profiling is requested, the binary self-terminates after TIMEOUT
        # seconds via its timer thread, so subprocess.run completes normally.
        run_timeout = TIMEOUT
        if profile_dir is not None:
            log_path = os.path.join(profile_dir, "solution_log.jsonl")
            cpu_profile_path = os.path.join(profile_dir, "cpu_profile.txt")
            solve_cmd += [
                "--solution-log", log_path,
                "--profile-output", cpu_profile_path,
                "--profile-time", str(TIMEOUT),
            ]
            # Give the binary a 5s grace period to write the profile and exit.
            run_timeout = TIMEOUT + 5

        elapsed: Optional[float] = None

        try:
            result = subprocess.run(
                solve_cmd,
                capture_output=True,
                text=True,
                timeout=run_timeout,
                cwd=runner_dir,
            )
            for line in result.stdout.strip().split("\n"):
                if line.startswith("Time:"):
                    elapsed = float(line.split(":")[1].strip())
        except subprocess.TimeoutExpired:
            # Process is killed by subprocess.run; check if save_solution was called.
            elapsed = float(TIMEOUT)

        # If no solution file was written, this seed produced nothing.
        try:
            if os.path.getsize(solution_file.name) == 0:
                return None, elapsed
        except OSError:
            return None, elapsed

        # Evaluate whatever solution was saved (partial or complete).
        eval_cmd = [
            "target/release/algo-runner",
            "eval",
            TRACK_ID,
            str(seed),
            solution_file.name,
        ]
        try:
            eval_result = subprocess.run(
                eval_cmd,
                capture_output=True,
                text=True,
                timeout=TIMEOUT,
                cwd=runner_dir,
            )
            if eval_result.returncode != 0:
                return None, elapsed
            for line in eval_result.stdout.strip().split("\n"):
                if line.startswith("Quality:"):
                    quality = float(line.split(":")[1].strip()) / 1_000_000.0
                    return quality, elapsed
        except Exception as e:
            logger.warning(f"Seed {seed} eval failed: {e}")
            return None, elapsed

    return None, elapsed


def run_seeds_batch(
    num_seeds: int,
    start_seed: int = 0,
    profile_dir: Optional[str] = None,
) -> Tuple[List[float], List[float], int, Optional[float]]:
    """Run num_seeds seeds starting from start_seed.

    If profile_dir is given, seed PROFILE_SEED is run with profiling flags
    (provided it falls within the requested range).

    Returns (qualities, times, successful_runs, profile_elapsed) where
    profile_elapsed is the actual wall-clock runtime of the profiled seed
    (None if the profiled seed was not in this batch).
    """
    runner_dir = os.path.join(os.getcwd(), "algo-runner")
    qualities = []
    times = []
    successful_runs = 0
    profile_elapsed: Optional[float] = None

    for seed in range(start_seed, start_seed + num_seeds):
        pd = profile_dir if (profile_dir is not None and seed == PROFILE_SEED) else None
        quality, elapsed = run_seed(seed, runner_dir, profile_dir=pd)
        if pd is not None:
            profile_elapsed = elapsed
        if quality is not None and elapsed is not None:
            qualities.append(quality)
            times.append(elapsed)
            successful_runs += 1
        else:
            logger.warning(f"Seed {seed} produced no solution")

    return qualities, times, successful_runs, profile_elapsed


# ---------------------------------------------------------------------------
# Runtime profiling — report assembly from profile_dir
# ---------------------------------------------------------------------------

def _eval_snapshot(snapshot_path: str, runner_dir: str) -> Optional[float]:
    """Evaluate a saved solution snapshot and return quality (scaled), or None."""
    eval_cmd = [
        "target/release/algo-runner",
        "eval",
        TRACK_ID,
        str(PROFILE_SEED),
        snapshot_path,
    ]
    try:
        result = subprocess.run(
            eval_cmd,
            capture_output=True,
            text=True,
            timeout=30,
            cwd=runner_dir,
        )
        if result.returncode != 0:
            return None
        for line in result.stdout.strip().split("\n"):
            if line.startswith("Quality:"):
                return float(line.split(":")[1].strip()) / 1_000_000.0
    except Exception:
        pass
    return None


def _format_solution_timeline(
    entries: List[Dict],
    runner_dir: str,
    profile_dir: str,
    actual_runtime: Optional[float] = None,
) -> str:
    """Evaluate each saved snapshot and format a quality-over-time table.

    Only rows with valid quality values are shown; invalid solutions (constraint
    violations) are counted separately and reported at the bottom.
    """
    runtime = actual_runtime if actual_runtime is not None else float(TIMEOUT)
    pct = runtime / TIMEOUT * 100.0

    if not entries:
        return (
            f"No solutions were saved during the {runtime:.1f}s run "
            f"({pct:.0f}% of {TIMEOUT}s budget)."
        )

    rows = []
    invalid_count = 0
    for entry in entries:
        elapsed_ms = entry.get("elapsed_ms", 0)
        snapshot_name = entry.get("snapshot_file", "")
        snapshot_path = os.path.join(profile_dir, snapshot_name)

        quality: Optional[float] = None
        if snapshot_name and os.path.exists(snapshot_path):
            quality = _eval_snapshot(snapshot_path, runner_dir)

        if quality is None:
            invalid_count += 1
        else:
            rows.append({"elapsed_s": elapsed_ms / 1000.0, "quality": quality})

    header = (
        f"Solution timeline (seed {PROFILE_SEED}, "
        f"algorithm ran {runtime:.1f}s / {TIMEOUT}s budget = {pct:.0f}%):"
    )
    lines = [header]

    if not rows:
        lines.append(
            f"  All {len(entries)} save_solution call(s) produced invalid solutions "
            f"(constraint violations — score would be {FAILURE_SCORE:.0f})."
        )
        return "\n".join(lines)

    if any(r["quality"] < 0 for r in rows):
        lines.append("  (negative quality = makespan worse than baseline algorithm's final score)")
    lines.append(f"  {'Elapsed (s)':<14} Quality    (delta vs prev)")
    lines.append(f"  {'-----------':<14} -------    -----------------")
    prev_quality = None
    for row in rows:
        q = row["quality"]
        delta_str = f"({q - prev_quality:+.6f})" if prev_quality is not None else ""
        lines.append(f"  {row['elapsed_s']:<14.3f} {q:<10.6f} {delta_str}")
        prev_quality = q

    if invalid_count:
        lines.append(f"\n  ({invalid_count} save(s) produced invalid solutions and are not shown)")

    lines.append(f"\n  Algorithm terminated at {runtime:.1f}s ({pct:.0f}% of {TIMEOUT}s limit).")

    return "\n".join(lines)


def _build_profile_report(
    runner_dir: str,
    profile_dir: str,
    actual_runtime: Optional[float] = None,
) -> str:
    """Assemble solution timeline + CPU profile from a profile_dir collected
    during a prior run_seed(..., profile_dir=...) call."""
    log_path = os.path.join(profile_dir, "solution_log.jsonl")
    cpu_profile_path = os.path.join(profile_dir, "cpu_profile.txt")

    timeline_entries: List[Dict] = []
    if os.path.exists(log_path):
        with open(log_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    timeline_entries.append(json.loads(line))
                except json.JSONDecodeError:
                    pass

    parts = []
    timeline_text = _format_solution_timeline(
        timeline_entries, runner_dir, profile_dir, actual_runtime
    )
    parts.append(f"### Solution Timeline\n{timeline_text}")

    if os.path.exists(cpu_profile_path):
        with open(cpu_profile_path) as f:
            cpu_text = f.read().strip()
        if cpu_text:
            parts.append(f"### CPU Profile\n{cpu_text}")

    return "\n\n".join(parts)


def _attach_profile(
    result: EvaluationResult,
    runner_dir: str,
    profile_dir: str,
    actual_runtime: Optional[float] = None,
) -> EvaluationResult:
    """Assemble the runtime profile from profile_dir and attach it to result.artifacts['feedback']."""
    try:
        report = _build_profile_report(runner_dir, profile_dir, actual_runtime)
        if report:
            existing = result.artifacts.get("feedback", "")
            separator = "\n\n" if existing else ""
            result.artifacts["feedback"] = existing + separator + report
            logger.info("Runtime profile attached to evaluation result.")
    except Exception as e:
        logger.warning(f"Profile report assembly failed (non-fatal): {e}")
    return result


# ---------------------------------------------------------------------------
# Failure / success result helpers
# ---------------------------------------------------------------------------

def _make_failure_result(compile_failure: bool, success_failure: bool, stderr: str = "") -> EvaluationResult:
    return EvaluationResult(
        metrics={
            "combined_score": FAILURE_SCORE,
            "time_percentage": 0.0,
            "program_successfully_compiles": 0.0 if compile_failure else 1.0,
            # Compile failures cannot produce a valid solution.
            "produces_valid_solutions": 0.0 if (compile_failure or success_failure) else 1.0,
        },
        artifacts={"stderr": stderr} if stderr else {},
    )


def _make_result(qualities: List[float], times: List[float], successful_runs: int, total_runs: int) -> EvaluationResult:
    all_valid = successful_runs == total_runs

    if not qualities:
        return _make_failure_result(compile_failure=False, success_failure=True)

    avg_btb = sum(qualities) / len(qualities)
    time_percentage = (sum(times) / len(times) / TIMEOUT) * 100.0

    logger.info(
        f"Evaluation complete: score={avg_btb:.6f}, "
        f"time_percentage={time_percentage:.1f}%, all_valid={all_valid}"
    )

    return EvaluationResult(
        metrics={
            "combined_score": float(avg_btb),
            "time_percentage": float(time_percentage),
            "program_successfully_compiles": 1.0,
            "produces_valid_solutions": 1.0 if all_valid else 0.0,
        },
    )


# ---------------------------------------------------------------------------
# Cascade evaluation stages
# ---------------------------------------------------------------------------

def _run_additional_seeds(start_seed: int, count: int) -> None:
    tig_evolve_dir = _stage_cache["tig_evolve_dir"]
    original_dir = os.getcwd()
    os.chdir(tig_evolve_dir)
    try:
        profile_dir = _stage_cache.get("profile_dir")
        q, t, s, pe = run_seeds_batch(count, start_seed=start_seed, profile_dir=profile_dir)
        _stage_cache["qualities"].extend(q)
        _stage_cache["times"].extend(t)
        _stage_cache["successful_runs"] += s
        _stage_cache["total_runs"] += count
        if pe is not None:
            _stage_cache["profile_elapsed"] = pe
    finally:
        os.chdir(original_dir)


def evaluate_stage1(program_path: str) -> EvaluationResult:
    _stage_cache.clear()

    tig_evolve_dir = _EXAMPLE_ROOT
    original_dir = os.getcwd()
    os.chdir(tig_evolve_dir)

    try:
        build_success, build_stderr = build_algorithm_code(program_path, tig_evolve_dir)

        # Create the profile tmpdir here so it outlives the stage2 call.
        profile_tmpdir = tempfile.TemporaryDirectory()

        _stage_cache.update({
            "tig_evolve_dir": tig_evolve_dir,
            "qualities": [],
            "times": [],
            "successful_runs": 0,
            "total_runs": 0,
            "profile_tmpdir": profile_tmpdir,        # keeps tmpdir alive
            "profile_dir": profile_tmpdir.name,
        })

        if not build_success:
            logger.info("Stage 1 (compile): FAILED")
            return _make_failure_result(compile_failure=True, success_failure=False, stderr=build_stderr)
    finally:
        os.chdir(original_dir)

    logger.info("Stage 1 (compile): SUCCESS")
    # combined_score used by the framework's _passes_threshold gate
    return EvaluationResult(
        metrics={
            "combined_score": 0.001,
            "time_percentage": 0.0,
            "program_successfully_compiles": 1.0,
            "produces_valid_solutions": 1.0,
        },
    )


def evaluate_stage2(program_path: str) -> EvaluationResult:
    """Run quick seeds to check for valid solutions, then run all remaining seeds.

    Seed PROFILE_SEED is run with profiling flags during the normal evaluation
    — no extra wall-clock time is spent on profiling.
    """
    if not _stage_cache:
        return evaluate(program_path)

    # Quick check: run a small batch (includes PROFILE_SEED) and verify valid solutions.
    _run_additional_seeds(0, CASCADE_STAGE2_SEEDS)
    quick_successful = _stage_cache["successful_runs"]
    quick_total = _stage_cache["total_runs"]

    if quick_successful < quick_total:
        logger.info(f"Stage 2 (quick check): {quick_successful}/{quick_total} seeds valid — stopping")
        result = _make_failure_result(compile_failure=False, success_failure=True)
        tig_evolve_dir = _stage_cache["tig_evolve_dir"]
        runner_dir = os.path.join(tig_evolve_dir, "algo-runner")
        return _attach_profile(result, runner_dir, _stage_cache["profile_dir"], _stage_cache.get("profile_elapsed"))

    # Early stop: if stage 2 score is below threshold, don't proceed to full run.
    quick_avg = sum(_stage_cache["qualities"]) / len(_stage_cache["qualities"]) if _stage_cache["qualities"] else 0.0
    if quick_avg < CASCADE_STAGE2_SCORE_THRESHOLD:
        logger.info(f"Stage 2 (quick check): score {quick_avg:.6f} below threshold {CASCADE_STAGE2_SCORE_THRESHOLD} — stopping")
        result = _make_result(
            _stage_cache["qualities"],
            _stage_cache["times"],
            _stage_cache["successful_runs"],
            _stage_cache["total_runs"],
        )
        tig_evolve_dir = _stage_cache["tig_evolve_dir"]
        runner_dir = os.path.join(tig_evolve_dir, "algo-runner")
        return _attach_profile(result, runner_dir, _stage_cache["profile_dir"], _stage_cache.get("profile_elapsed"))

    logger.info(f"Stage 2 (quick check): {quick_successful}/{quick_total} seeds valid, score {quick_avg:.6f} — proceeding to full run")

    # All quick seeds passed — run remaining seeds for the full score.
    already_run = _stage_cache["total_runs"]
    seeds_to_run = CASCADE_STAGE3_SEEDS - already_run
    if seeds_to_run > 0:
        _run_additional_seeds(already_run, seeds_to_run)

    logger.info(f"Stage 2 (full run): {_stage_cache['successful_runs']}/{_stage_cache['total_runs']} seeds complete")

    result = _make_result(
        _stage_cache["qualities"],
        _stage_cache["times"],
        _stage_cache["successful_runs"],
        _stage_cache["total_runs"],
    )

    tig_evolve_dir = _stage_cache["tig_evolve_dir"]
    runner_dir = os.path.join(tig_evolve_dir, "algo-runner")
    return _attach_profile(result, runner_dir, _stage_cache["profile_dir"])


def evaluate(program_path: str) -> EvaluationResult:
    tig_evolve_dir = _EXAMPLE_ROOT
    original_dir = os.getcwd()
    os.chdir(tig_evolve_dir)

    try:
        build_success, build_stderr = build_algorithm_code(program_path, tig_evolve_dir)

        if not build_success:
            return _make_failure_result(compile_failure=True, success_failure=False, stderr=build_stderr)

        with tempfile.TemporaryDirectory() as profile_dir:
            runner_dir = os.path.join(tig_evolve_dir, "algo-runner")
            qualities, times, successful_runs, profile_elapsed = run_seeds_batch(
                NUM_SEEDS, profile_dir=profile_dir
            )
            result = _make_result(qualities, times, successful_runs, NUM_SEEDS)
            result = _attach_profile(result, runner_dir, profile_dir, profile_elapsed)

        return result

    except Exception as e:
        logger.exception(f"Unexpected error during evaluation: {e}")
        return _make_failure_result(compile_failure=True, success_failure=False, stderr=str(e))
    finally:
        os.chdir(original_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    if len(sys.argv) > 1:
        result = evaluate(sys.argv[1])

        print("\n" + "="*60)
        print("EVALUATION RESULTS")
        print("="*60)
        print(f"Score (avg BTB):   {result.metrics['combined_score']:.6f}")
        print(f"Time Used:         {result.metrics['time_percentage']:.1f}%")
        print(f"Compiles:          {bool(result.metrics['program_successfully_compiles'])}")
        print(f"Valid Solutions:   {bool(result.metrics['produces_valid_solutions'])}")
        print("="*60)

        if "feedback" in result.artifacts:
            print(f"\nProfile:\n{result.artifacts['feedback'][:2000]}")
        if "stderr" in result.artifacts:
            print(f"\nStderr: {result.artifacts['stderr'][:500]}...")
    else:
        print("Usage: python evaluator.py <path_to_algorithm.rs>")
