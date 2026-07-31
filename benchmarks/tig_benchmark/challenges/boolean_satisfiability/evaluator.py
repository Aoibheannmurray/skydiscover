import glob
import math
import os
import subprocess
import sys
import tempfile
import time
import logging
from typing import Dict, List, Optional, Tuple

_EXAMPLE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, _EXAMPLE_ROOT)
from skydiscover.evaluation.evaluation_result import EvaluationResult

logger = logging.getLogger("benchmarks.tig_benchmark.boolean_satisfiability.evaluator")

TIG_CHALLENGES_DIR = os.path.abspath(os.path.join(_EXAMPLE_ROOT, "../../..", "tig-challenges"))
TIG_CHALLENGE_NAME = "satisfiability"
TRACK_ID = "n_vars=100000,ratio=4150"

NUM_SEEDS = 10
TIMEOUT = 180
BUILD_TIMEOUT = 180

CASCADE_STAGE2_SEEDS = 4
# Threshold for advancing to stage 3 is configured in config.yaml, not here

_stage_cache: Dict = {}


def get_instance_files() -> List[str]:
    datasets_dir = os.path.join(
        TIG_CHALLENGES_DIR, "datasets", TIG_CHALLENGE_NAME, "train", TRACK_ID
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


def run_instances_batch(instance_files: List[str]) -> Tuple[List[float], List[float], int, int]:
    """Run instances. Returns (qualities, times, num_timeouts, num_failures).

    num_timeouts: instances where the solver exceeded TIMEOUT.
    num_failures: instances that produced no valid solution (superset of timeouts).
    """
    qualities = []
    times = []
    num_timeouts = 0
    num_failures = 0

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

    return qualities, times, num_timeouts, num_failures


def _make_result(
    qualities: List[float],
    times: List[float],
    num_timeouts: int,
    num_failures: int,
    compile_failure: bool = False,
) -> EvaluationResult:
    if qualities:
        avg_btb = sum(qualities) / len(qualities)
        variance = sum((q - avg_btb) ** 2 for q in qualities) / len(qualities)
        std_btb = math.sqrt(variance)
    else:
        avg_btb = 0.0
        std_btb = 0.0

    avg_time = sum(times) / len(times) if times else 0.0
    if avg_btb < 1.0:
        combined_score = 0.5*avg_btb
    else:
        combined_score = 0.5*avg_btb + 0.5*30.0/avg_time
    logger.info(
        f"Evaluation: combined_score={combined_score:.6f}, std_btb={std_btb:.6f}, "
        f"avg_time={avg_time:.2f}s, num_timeouts={num_timeouts}, num_failures={num_failures}"
    )

    return EvaluationResult(
        metrics={
            "combined_score": float(combined_score),
            "std_btb": float(std_btb),
            "avg_time": float(avg_time),
            "num_timeouts": float(num_timeouts),
            "num_failures": float(num_failures),
            "compile_failure": 1.0 if compile_failure else 0.0,
        },
    )


def evaluate_stage1(program_path: str) -> EvaluationResult:
    """Stage 1: compile only. Returns combined_score=-1.0 on failure."""
    _stage_cache.clear()
    _stage_cache.update({"qualities": [], "times": [], "num_timeouts": 0, "num_failures": 0})

    build_success, build_stderr = build_algorithm_code(program_path)

    if not build_success:
        logger.info("Stage 1 (compile): FAILED")
        return EvaluationResult(
            metrics={
                "combined_score": -1.0, "std_btb": 0.0, "avg_time": 0.0,
                "num_timeouts": 0.0, "num_failures": 0.0, "compile_failure": 1.0,
            },
            artifacts={"stderr": build_stderr} if build_stderr else {},
        )

    logger.info("Stage 1 (compile): SUCCESS")
    return EvaluationResult(
        metrics={
            "combined_score": 0.001, "std_btb": 0.0, "avg_time": 0.0,
            "num_timeouts": 0.0, "num_failures": 0.0, "compile_failure": 0.0,
        },
    )


def evaluate_stage2(program_path: str) -> EvaluationResult:
    """Stage 2: run first 5 seeds. Framework decides whether to advance to stage 3."""
    if not _stage_cache:
        return evaluate(program_path)

    stage2_instances = get_instance_files()[:CASCADE_STAGE2_SEEDS]

    q, t, timeouts, failures = run_instances_batch(stage2_instances)
    _stage_cache["qualities"].extend(q)
    _stage_cache["times"].extend(t)
    _stage_cache["num_timeouts"] += timeouts
    _stage_cache["num_failures"] += failures

    logger.info(f"Stage 2: {CASCADE_STAGE2_SEEDS} seeds complete")

    return _make_result(
        _stage_cache["qualities"], _stage_cache["times"],
        _stage_cache["num_timeouts"], _stage_cache["num_failures"],
    )


def evaluate_stage3(program_path: str) -> EvaluationResult:
    """Stage 3: run remaining seeds and return combined result with stage 2."""
    if not _stage_cache:
        return evaluate(program_path)

    all_instances = get_instance_files()[:NUM_SEEDS]
    remaining_instances = all_instances[CASCADE_STAGE2_SEEDS:]

    if remaining_instances:
        q, t, timeouts, failures = run_instances_batch(remaining_instances)
        _stage_cache["qualities"].extend(q)
        _stage_cache["times"].extend(t)
        _stage_cache["num_timeouts"] += timeouts
        _stage_cache["num_failures"] += failures

    logger.info(f"Stage 3: {len(all_instances)} total seeds complete")

    return _make_result(
        _stage_cache["qualities"], _stage_cache["times"],
        _stage_cache["num_timeouts"], _stage_cache["num_failures"],
    )


def evaluate(program_path: str) -> EvaluationResult:
    """Non-cascade full evaluation."""
    build_success, build_stderr = build_algorithm_code(program_path)

    if not build_success:
        return EvaluationResult(
            metrics={
                "combined_score": -1.0, "std_btb": 0.0, "avg_time": 0.0,
                "num_timeouts": 0.0, "num_failures": 0.0, "compile_failure": 1.0,
            },
            artifacts={"stderr": build_stderr} if build_stderr else {},
        )

    all_instances = get_instance_files()[:NUM_SEEDS]
    qualities, times, num_timeouts, num_failures = run_instances_batch(all_instances)

    return _make_result(qualities, times, num_timeouts, num_failures)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    if len(sys.argv) > 1:
        result = evaluate(sys.argv[1])

        print("\n" + "=" * 60)
        print("EVALUATION RESULTS")
        print("=" * 60)
        print(f"Combined Score (avg BTB): {result.metrics['combined_score']:.6f}")
        print(f"Std BTB:                  {result.metrics['std_btb']:.6f}")
        print(f"Avg Time:                 {result.metrics['avg_time']:.2f}s")
        print(f"Num Timeouts:             {int(result.metrics['num_timeouts'])}")
        print(f"Num Failures:             {int(result.metrics['num_failures'])}")
        print(f"Compile Failure:          {bool(result.metrics['compile_failure'])}")
        print("=" * 60)

        if "stderr" in result.artifacts:
            print(f"\nStderr: {result.artifacts['stderr'][:500]}...")
    else:
        print("Usage: python evaluator.py <path_to_algorithm.rs>")
