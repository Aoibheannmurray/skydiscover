import glob
import math
import os
import subprocess
import sys
import tempfile
import time
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

_EXAMPLE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, _EXAMPLE_ROOT)
from skydiscover.evaluation.evaluation_result import EvaluationResult

logger = logging.getLogger("benchmarks.tig_benchmark.quadratic_knapsack.evaluator")

TIG_CHALLENGES_DIR = os.path.abspath(os.path.join(_EXAMPLE_ROOT, "../../..", "tig-challenges"))
TIG_CHALLENGE_NAME = "knapsack"
TRACK_IDS = [
    "n_items=1000,budget=10",
    "n_items=1000,budget=25",
    "n_items=1000,budget=5",
    "n_items=5000,budget=10",
    "n_items=5000,budget=25",
]

NUM_SEEDS = 20
TIMEOUT = 600
BUILD_TIMEOUT = 60
NUM_WORKERS = int(os.environ.get("TIG_EVAL_WORKERS", "4"))

CASCADE_STAGE1_SEEDS = 1

_stage_cache: Dict[str, Dict] = {}


def get_instance_files(track_id: str) -> List[str]:
    datasets_dir = os.path.join(
        TIG_CHALLENGES_DIR, "datasets", TIG_CHALLENGE_NAME, "train", track_id
    )
    return sorted(glob.glob(os.path.join(datasets_dir, "*.txt")))


def build_algorithm_code(program_path: str) -> Tuple[bool, str]:
    abs_program_path = os.path.abspath(program_path)
    with open(abs_program_path, "r") as src:
        content = src.read()

    algo_path = os.path.join(TIG_CHALLENGES_DIR, "src", TIG_CHALLENGE_NAME, "algorithm.rs")
    with open(algo_path, "w") as f:
        f.write(content)

    try:
        result = subprocess.run(
            ["cargo", "build", "-r", "--bin", "tig_solver", "--features", f"solver,{TIG_CHALLENGE_NAME}"],
            cwd=TIG_CHALLENGES_DIR,
            capture_output=True,
            text=True,
            timeout=BUILD_TIMEOUT,
        )
        return (result.returncode == 0, result.stderr)
    except subprocess.TimeoutExpired:
        return (False, f"Build timeout ({BUILD_TIMEOUT}s exceeded)")
    except Exception as e:
        return (False, str(e))


def run_instance(instance_file: str) -> Tuple[Optional[float], float, bool]:
    """Run a single instance. Returns (quality, elapsed_seconds, timed_out)."""
    with tempfile.NamedTemporaryFile(suffix=".solution") as solution_file:
        solve_cmd = [
            "target/release/tig_solver",
            TIG_CHALLENGE_NAME,
            instance_file,
            solution_file.name,
        ]

        timed_out = False
        try:
            start = time.time()
            subprocess.run(
                solve_cmd,
                capture_output=True,
                text=True,
                timeout=TIMEOUT,
                cwd=TIG_CHALLENGES_DIR,
            )
            elapsed = time.time() - start
        except subprocess.TimeoutExpired:
            elapsed = float(TIMEOUT)
            timed_out = True

        try:
            if os.path.getsize(solution_file.name) == 0:
                return None, elapsed, timed_out
        except OSError:
            return None, elapsed, timed_out

        eval_cmd = [
            "target/release/tig_evaluator",
            TIG_CHALLENGE_NAME,
            instance_file,
            solution_file.name,
        ]
        try:
            eval_result = subprocess.run(
                eval_cmd,
                capture_output=True,
                text=True,
                timeout=TIMEOUT,
                cwd=TIG_CHALLENGES_DIR,
            )
            if eval_result.returncode != 0:
                return None, elapsed, timed_out
            for line in eval_result.stdout.strip().split("\n"):
                if line.startswith("Quality:"):
                    quality = float(line.split(":")[1].strip()) / 1_000_000.0
                    return quality, elapsed, timed_out
        except Exception as e:
            logger.warning(f"Instance {instance_file} eval failed: {e}")

    return None, elapsed, timed_out


def run_instances_batch(
    instance_files: List[str], num_workers: int = 0
) -> Tuple[List[float], List[float], int, int]:
    """Run instances. Returns (qualities, times, num_timeouts, num_failures).

    num_timeouts: instances where the solver exceeded TIMEOUT.
    num_failures: instances that produced no valid solution (superset of timeouts).
    """
    if num_workers <= 0:
        num_workers = NUM_WORKERS

    qualities = []
    times = []
    num_timeouts = 0
    num_failures = 0

    if num_workers <= 1:
        for instance_file in instance_files:
            quality, elapsed, timed_out = run_instance(instance_file)
            times.append(elapsed)
            if timed_out:
                num_timeouts += 1
            if quality is not None:
                qualities.append(quality)
            else:
                num_failures += 1
                logger.warning(f"Instance {instance_file} produced no solution")
    else:
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            future_to_file = {
                pool.submit(run_instance, f): f for f in instance_files
            }
            for future in as_completed(future_to_file):
                instance_file = future_to_file[future]
                quality, elapsed, timed_out = future.result()
                times.append(elapsed)
                if timed_out:
                    num_timeouts += 1
                if quality is not None:
                    qualities.append(quality)
                else:
                    num_failures += 1
                    logger.warning(f"Instance {instance_file} produced no solution")

    return qualities, times, num_timeouts, num_failures


def _make_track_key(track_id: str) -> str:
    return track_id.replace(",", "_").replace("=", "")


def _make_result(
    track_results: Dict[str, Tuple[List[float], List[float], int, int]],
    compile_failure: bool = False,
) -> EvaluationResult:
    metrics: Dict[str, float] = {}
    track_scores: List[float] = []
    total_timeouts = 0
    total_failures = 0
    all_times: List[float] = []

    for track_id in TRACK_IDS:
        if track_id not in track_results:
            continue
        qualities, times, num_timeouts, num_failures = track_results[track_id]

        if qualities:
            avg_btb = sum(qualities) / len(qualities)
            variance = sum((q - avg_btb) ** 2 for q in qualities) / len(qualities)
            std_btb = math.sqrt(variance)
        else:
            avg_btb = 0.0
            std_btb = 0.0

        track_score = -1.0 if num_failures > 0 else float(avg_btb)
        track_scores.append(track_score)
        total_timeouts += num_timeouts
        total_failures += num_failures
        all_times.extend(times)

        key = _make_track_key(track_id)
        metrics[f"score_{key}"] = track_score
        metrics[f"std_{key}"] = float(std_btb)

    if any(s == -1.0 for s in track_scores):
        combined_score = -1.0
    else:
        combined_score = sum(track_scores) / len(track_scores) if track_scores else 0.0

    avg_time = sum(all_times) / len(all_times) if all_times else 0.0

    metrics.update({
        "combined_score": combined_score,
        "avg_time": float(avg_time),
        "num_timeouts": float(total_timeouts),
        "num_failures": float(total_failures),
        "compile_failure": 1.0 if compile_failure else 0.0,
    })

    logger.info(
        f"Evaluation: combined_score={combined_score:.6f}, "
        f"avg_time={avg_time:.2f}s, num_timeouts={total_timeouts}, "
        f"num_failures={total_failures}, tracks={len(track_scores)}"
    )
    for track_id in TRACK_IDS:
        key = _make_track_key(track_id)
        if f"score_{key}" in metrics:
            logger.info(f"  {track_id}: score={metrics[f'score_{key}']:.6f}, std={metrics[f'std_{key}']:.6f}")

    return EvaluationResult(metrics=metrics)


def evaluate_stage1(program_path: str, num_workers: int = 0) -> EvaluationResult:
    """Stage 1: compile + run a small seed subset per track for quick screening."""
    _stage_cache.clear()
    for track_id in TRACK_IDS:
        _stage_cache[track_id] = {"qualities": [], "times": [], "num_timeouts": 0, "num_failures": 0}

    build_success, build_stderr = build_algorithm_code(program_path)

    if not build_success:
        logger.info("Stage 1 (compile): FAILED")
        return EvaluationResult(
            metrics={
                "combined_score": -1.0, "avg_time": 0.0,
                "num_timeouts": 0.0, "num_failures": 0.0, "compile_failure": 1.0,
            },
            artifacts={"stderr": build_stderr} if build_stderr else {},
        )

    logger.info("Stage 1 (compile): SUCCESS — running quick seeds")

    for track_id in TRACK_IDS:
        stage1_instances = get_instance_files(track_id)[:CASCADE_STAGE1_SEEDS]
        q, t, timeouts, failures = run_instances_batch(stage1_instances, num_workers)
        _stage_cache[track_id]["qualities"].extend(q)
        _stage_cache[track_id]["times"].extend(t)
        _stage_cache[track_id]["num_timeouts"] += timeouts
        _stage_cache[track_id]["num_failures"] += failures
        logger.info(f"Stage 1: {track_id} - {CASCADE_STAGE1_SEEDS} seeds complete")

    track_results = {
        tid: (c["qualities"], c["times"], c["num_timeouts"], c["num_failures"])
        for tid, c in _stage_cache.items()
    }
    return _make_result(track_results)


def evaluate_stage2(program_path: str, num_workers: int = 0) -> EvaluationResult:
    """Stage 2: run remaining seeds per track and return combined result with stage 1."""
    if not _stage_cache:
        return evaluate(program_path, num_workers)

    for track_id in TRACK_IDS:
        all_instances = get_instance_files(track_id)[:NUM_SEEDS]
        remaining_instances = all_instances[CASCADE_STAGE1_SEEDS:]

        if remaining_instances:
            q, t, timeouts, failures = run_instances_batch(remaining_instances, num_workers)
            _stage_cache[track_id]["qualities"].extend(q)
            _stage_cache[track_id]["times"].extend(t)
            _stage_cache[track_id]["num_timeouts"] += timeouts
            _stage_cache[track_id]["num_failures"] += failures

        logger.info(f"Stage 2: {track_id} - {len(all_instances)} total seeds complete")

    track_results = {
        tid: (c["qualities"], c["times"], c["num_timeouts"], c["num_failures"])
        for tid, c in _stage_cache.items()
    }
    return _make_result(track_results)


def evaluate(program_path: str, num_workers: int = 0) -> EvaluationResult:
    """Non-cascade full evaluation across all tracks."""
    build_success, build_stderr = build_algorithm_code(program_path)

    if not build_success:
        return EvaluationResult(
            metrics={
                "combined_score": -1.0, "avg_time": 0.0,
                "num_timeouts": 0.0, "num_failures": 0.0, "compile_failure": 1.0,
            },
            artifacts={"stderr": build_stderr} if build_stderr else {},
        )

    track_results: Dict[str, Tuple[List[float], List[float], int, int]] = {}
    for track_id in TRACK_IDS:
        all_instances = get_instance_files(track_id)[:NUM_SEEDS]
        qualities, times, num_timeouts, num_failures = run_instances_batch(all_instances, num_workers)
        track_results[track_id] = (qualities, times, num_timeouts, num_failures)
        logger.info(f"Track {track_id}: {len(all_instances)} seeds complete")

    return _make_result(track_results)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    import argparse as _ap
    _parser = _ap.ArgumentParser(description="Quadratic Knapsack Evaluator")
    _parser.add_argument("program_path", nargs="?", help="Path to algorithm.rs")
    _parser.add_argument("--workers", type=int, default=1, help="Number of parallel workers")
    _args = _parser.parse_args()

    if _args.program_path:
        result = evaluate(_args.program_path, _args.workers)

        print("\n" + "=" * 60)
        print("EVALUATION RESULTS")
        print("=" * 60)
        print(f"Combined Score (avg BTB): {result.metrics['combined_score']:.6f}")
        print(f"Avg Time:                 {result.metrics['avg_time']:.2f}s")
        print(f"Num Timeouts:             {int(result.metrics['num_timeouts'])}")
        print(f"Num Failures:             {int(result.metrics['num_failures'])}")
        print(f"Compile Failure:          {bool(result.metrics['compile_failure'])}")
        print("-" * 60)
        for track_id in TRACK_IDS:
            key = _make_track_key(track_id)
            score_key = f"score_{key}"
            std_key = f"std_{key}"
            if score_key in result.metrics:
                print(f"  {track_id:<30s} score={result.metrics[score_key]:.6f}  std={result.metrics[std_key]:.6f}")
        print("=" * 60)

        if "stderr" in result.artifacts:
            print(f"\nStderr: {result.artifacts['stderr'][:500]}...")
    else:
        print("Usage: python evaluator.py <path_to_algorithm.rs>")
