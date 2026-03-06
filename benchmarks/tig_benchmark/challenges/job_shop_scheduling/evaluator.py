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

NUM_SEEDS = 25
TRACK_ID = "n=50,s=flow_shop"
TIMEOUT = 60
BUILD_TIMEOUT = 100

CASCADE_STAGE2_SEEDS = 3
CASCADE_STAGE3_SEEDS = NUM_SEEDS
CASCADE_STAGE2_SCORE_THRESHOLD = 0.0099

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


def run_seed(seed: int, runner_dir: str) -> Tuple[Optional[float], Optional[float]]:
    """Run a single seed and return (quality, time_seconds).

    If the algorithm exceeds TIMEOUT but called save_solution before timing out,
    the saved solution is evaluated and the full TIMEOUT is recorded as the elapsed time.
    """
    with tempfile.NamedTemporaryFile(suffix=".solution") as solution_file:
        solve_cmd = [
            "target/release/algo-runner",
            "solve",
            TRACK_ID,
            str(seed),
            solution_file.name,
        ]

        elapsed: Optional[float] = None

        try:
            result = subprocess.run(
                solve_cmd,
                capture_output=True,
                text=True,
                timeout=TIMEOUT,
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
                return None, None
        except OSError:
            return None, None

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
                return None, None
            for line in eval_result.stdout.strip().split("\n"):
                if line.startswith("Quality:"):
                    quality = float(line.split(":")[1].strip()) / 1_000_000.0
                    return quality, elapsed
        except Exception as e:
            logger.warning(f"Seed {seed} eval failed: {e}")
            return None, None

    return None, None


def run_seeds_batch(
    num_seeds: int,
    start_seed: int = 0,
) -> Tuple[List[float], List[float], int]:
    runner_dir = os.path.join(os.getcwd(), "algo-runner")
    qualities = []
    times = []
    successful_runs = 0

    for seed in range(start_seed, start_seed + num_seeds):
        quality, elapsed = run_seed(seed, runner_dir)
        if quality is not None and elapsed is not None:
            qualities.append(quality)
            times.append(elapsed)
            successful_runs += 1
        else:
            logger.warning(f"Seed {seed} produced no solution")

    return qualities, times, successful_runs


def _make_failure_result(compile_failure: bool, success_failure: bool, stderr: str = "") -> EvaluationResult:
    return EvaluationResult(
        metrics={
            "combined_score": FAILURE_SCORE,
            "time_percentage": 0.0,
            "program_successfully_compiles": 0.0 if compile_failure else 1.0,
            "produces_valid_solutions": 0.0 if success_failure else 1.0,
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


def _run_additional_seeds(start_seed: int, count: int) -> None:
    tig_evolve_dir = _stage_cache["tig_evolve_dir"]
    original_dir = os.getcwd()
    os.chdir(tig_evolve_dir)
    try:
        q, t, s = run_seeds_batch(count, start_seed=start_seed)
        _stage_cache["qualities"].extend(q)
        _stage_cache["times"].extend(t)
        _stage_cache["successful_runs"] += s
        _stage_cache["total_runs"] += count
    finally:
        os.chdir(original_dir)


def evaluate_stage1(program_path: str) -> EvaluationResult:
    _stage_cache.clear()

    tig_evolve_dir = _EXAMPLE_ROOT
    original_dir = os.getcwd()
    os.chdir(tig_evolve_dir)

    try:
        build_success, build_stderr = build_algorithm_code(program_path, tig_evolve_dir)

        _stage_cache.update({
            "tig_evolve_dir": tig_evolve_dir,
            "qualities": [],
            "times": [],
            "successful_runs": 0,
            "total_runs": 0,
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

    Returns -1,000,000 immediately if any quick seed fails to produce a solution.
    Otherwise continues to run all seeds and returns the final score.
    """
    if not _stage_cache:
        return evaluate(program_path)

    # Quick check: run a small batch and verify all produce valid solutions.
    _run_additional_seeds(0, CASCADE_STAGE2_SEEDS)
    quick_successful = _stage_cache["successful_runs"]
    quick_total = _stage_cache["total_runs"]

    if quick_successful < quick_total:
        logger.info(f"Stage 2 (quick check): {quick_successful}/{quick_total} seeds valid — stopping")
        return _make_failure_result(compile_failure=False, success_failure=True)

    # Early stop: if stage 2 score is below threshold, don't proceed to full run.
    quick_avg = sum(_stage_cache["qualities"]) / len(_stage_cache["qualities"]) if _stage_cache["qualities"] else 0.0
    if quick_avg < CASCADE_STAGE2_SCORE_THRESHOLD:
        logger.info(f"Stage 2 (quick check): score {quick_avg:.6f} below threshold {CASCADE_STAGE2_SCORE_THRESHOLD} — stopping")
        return _make_result(
            _stage_cache["qualities"],
            _stage_cache["times"],
            _stage_cache["successful_runs"],
            _stage_cache["total_runs"],
        )

    logger.info(f"Stage 2 (quick check): {quick_successful}/{quick_total} seeds valid, score {quick_avg:.6f} — proceeding to full run")

    # All quick seeds passed — run remaining seeds for the full score.
    already_run = _stage_cache["total_runs"]
    seeds_to_run = CASCADE_STAGE3_SEEDS - already_run
    if seeds_to_run > 0:
        _run_additional_seeds(already_run, seeds_to_run)

    logger.info(f"Stage 2 (full run): {_stage_cache['successful_runs']}/{_stage_cache['total_runs']} seeds complete")

    return _make_result(
        _stage_cache["qualities"],
        _stage_cache["times"],
        _stage_cache["successful_runs"],
        _stage_cache["total_runs"],
    )


def evaluate(program_path: str) -> EvaluationResult:
    tig_evolve_dir = _EXAMPLE_ROOT
    original_dir = os.getcwd()
    os.chdir(tig_evolve_dir)

    try:
        build_success, build_stderr = build_algorithm_code(program_path, tig_evolve_dir)

        if not build_success:
            return _make_failure_result(compile_failure=True, success_failure=False, stderr=build_stderr)

        qualities, times, successful_runs = run_seeds_batch(NUM_SEEDS)

        return _make_result(qualities, times, successful_runs, NUM_SEEDS)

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

        if "stderr" in result.artifacts:
            print(f"\nStderr: {result.artifacts['stderr'][:500]}...")
    else:
        print("Usage: python evaluator.py <path_to_algorithm.rs>")
