import os
import subprocess
import logging
from typing import List, Dict, Tuple
import sys

_EXAMPLE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, _EXAMPLE_ROOT)
from tig import run_test
from skydiscover.evaluation.evaluation_result import EvaluationResult

logger = logging.getLogger("benchmarks.tig_benchmark.job_shop_scheduling.evaluator")

NUM_SEEDS = 50
TRACK_ID = "n=50,s=flow_shop"
TIMEOUT = 60
BUILD_TIMEOUT = 60

CASCADE_STAGE2_SEEDS = 5
CASCADE_STAGE3_SEEDS = NUM_SEEDS

_stage_cache: Dict = {}


def build_algorithm_code(program_path: str, tig_evolve_dir: str) -> Tuple[bool, str, str]:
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
        return (result.returncode == 0, result.stdout, result.stderr)
    except subprocess.TimeoutExpired:
        return (False, "", f"Build timeout ({BUILD_TIMEOUT}s exceeded)")
    except Exception as e:
        return (False, "", str(e))


def run_seeds_batch(
    num_seeds: int,
    timeout: float,
    start_seed: int = 0,
) -> Tuple[List[float], List[float], int]:
    qualities = []
    times = []
    successful_runs = 0

    for seed in range(start_seed, start_seed + num_seeds):
        try:
            quality, time_seconds, memory = run_test(TRACK_ID, seed, timeout=timeout)
            if quality is not None and time_seconds is not None and memory is not None:
                qualities.append(float(quality) / 1_000_000.0)
                times.append(float(time_seconds))
                successful_runs += 1
        except subprocess.TimeoutExpired:
            logger.warning(f"Seed {seed} timed out")
        except Exception as e:
            logger.warning(f"Seed {seed} failed: {e}")

    return qualities, times, successful_runs


def _make_error_result(error: str, stage: str, **extra_artifacts) -> EvaluationResult:
    return EvaluationResult(
        metrics={
            "combined_score": 0.0,
            "min_btb": 0.0,
            "max_btb": 0.0,
            "std_btb": 0.0,
            "compile_success": 0.0 if stage == "compilation" else 1.0,
            "successful_runs": 0,
            "avg_time": 0.0,
        },
        artifacts={
            "error": error,
            "stage": stage,
            **extra_artifacts,
        },
    )


def _make_result_from_accumulated() -> EvaluationResult:
    qualities = _stage_cache["qualities"]
    times = _stage_cache["times"]
    successful_runs = _stage_cache["successful_runs"]
    total_runs = _stage_cache["total_runs"]

    if not qualities:
        return EvaluationResult(
            metrics={
                "combined_score": 0.0,
                "min_btb": 0.0,
                "max_btb": 0.0,
                "std_btb": 0.0,
                "compile_success": 1.0,
                "successful_runs": 0,
                "avg_time": 0.0,
            },
            artifacts={
                "error": "No successful evaluations",
                "stage": "runtime",
                "total_runs": total_runs,
            },
        )

    avg_btb = sum(qualities) / len(qualities)
    std_btb = (sum((q - avg_btb) ** 2 for q in qualities) / len(qualities)) ** 0.5
    avg_time = sum(times) / len(times)
    score = avg_btb

    return EvaluationResult(
        metrics={
            "combined_score": float(score),
            "min_btb": float(min(qualities)),
            "max_btb": float(max(qualities)),
            "std_btb": float(std_btb),
            "compile_success": 1.0,
            "successful_runs": successful_runs,
            "avg_time": float(avg_time),
        },
        artifacts={
            "total_runs": total_runs,
        },
    )


def _run_additional_seeds(start_seed: int, count: int) -> None:
    tig_evolve_dir = _stage_cache["tig_evolve_dir"]
    original_dir = os.getcwd()
    os.chdir(tig_evolve_dir)
    try:
        q, t, s = run_seeds_batch(count, TIMEOUT, start_seed=start_seed)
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
        build_success, build_stdout, build_stderr = build_algorithm_code(
            program_path, tig_evolve_dir
        )

        _stage_cache.update({
            "tig_evolve_dir": tig_evolve_dir,
            "qualities": [],
            "times": [],
            "successful_runs": 0,
            "total_runs": 0,
        })

        if not build_success:
            logger.info("Stage 1 (compile): FAILED")
            return _make_error_result(
                "Compilation failed", "compilation",
                stderr=build_stderr, stdout=build_stdout,
            )
    finally:
        os.chdir(original_dir)

    logger.info("Stage 1 (compile): SUCCESS")
    return EvaluationResult(
        metrics={
            "combined_score": 0.001,
            "min_btb": 0.0,
            "max_btb": 0.0,
            "std_btb": 0.0,
            "compile_success": 1.0,
            "successful_runs": 0,
            "avg_time": 0.0,
        },
        artifacts={"stage": "compilation"},
    )


def evaluate_stage2(program_path: str) -> EvaluationResult:
    if not _stage_cache:
        return evaluate(program_path)

    _run_additional_seeds(0, CASCADE_STAGE2_SEEDS)

    avg = sum(_stage_cache["qualities"]) / max(len(_stage_cache["qualities"]), 1)
    logger.info(f"Stage 2 complete: {_stage_cache['total_runs']} seeds, avg_btb={avg:.6f}")

    return _make_result_from_accumulated()


def evaluate_stage3(program_path: str) -> EvaluationResult:
    if not _stage_cache:
        return evaluate(program_path)

    already_run = _stage_cache["total_runs"]
    seeds_to_run = CASCADE_STAGE3_SEEDS - already_run
    if seeds_to_run > 0:
        _run_additional_seeds(already_run, seeds_to_run)

    avg = sum(_stage_cache["qualities"]) / max(len(_stage_cache["qualities"]), 1)
    logger.info(f"Stage 3 complete: {_stage_cache['total_runs']} seeds, avg_btb={avg:.6f}")

    return _make_result_from_accumulated()


def evaluate(program_path: str) -> EvaluationResult:
    tig_evolve_dir = _EXAMPLE_ROOT
    original_dir = os.getcwd()
    os.chdir(tig_evolve_dir)

    try:
        build_success, build_stdout, build_stderr = build_algorithm_code(
            program_path, tig_evolve_dir
        )

        if not build_success:
            return _make_error_result(
                "Compilation failed", "compilation",
                stderr=build_stderr, stdout=build_stdout,
            )

        qualities, times, successful_runs = run_seeds_batch(NUM_SEEDS, TIMEOUT)
        total_runs = NUM_SEEDS

        if not qualities:
            return EvaluationResult(
                metrics={
                    "combined_score": 0.0,
                    "min_btb": 0.0,
                    "max_btb": 0.0,
                    "std_btb": 0.0,
                    "compile_success": 1.0,
                    "successful_runs": 0,
                    "avg_time": 0.0,
                },
                artifacts={
                    "error": "No successful evaluations",
                    "stage": "runtime",
                    "total_runs": total_runs,
                },
            )

        avg_btb = sum(qualities) / len(qualities)
        std_btb = (sum((q - avg_btb) ** 2 for q in qualities) / len(qualities)) ** 0.5
        avg_time = sum(times) / len(times)
        score = avg_btb

        logger.info(f"Evaluation complete: score={score:.4f}")
        return EvaluationResult(
            metrics={
                "combined_score": float(score),
                "min_btb": float(min(qualities)),
                "max_btb": float(max(qualities)),
                "std_btb": float(std_btb),
                "compile_success": 1.0,
                "successful_runs": successful_runs,
                "avg_time": float(avg_time),
            },
            artifacts={
                "total_runs": total_runs,
            },
        )

    except Exception as e:
        logger.exception(f"Unexpected error during evaluation: {e}")
        return _make_error_result(str(e), "evaluation")
    finally:
        os.chdir(original_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    if len(sys.argv) > 1:
        result = evaluate(sys.argv[1])

        print(f"\nCombined Score:           {result.metrics['combined_score']:.6f}")
        print(f"Min BTB:                  {result.metrics['min_btb']:.6f}")
        print(f"Max BTB:                  {result.metrics['max_btb']:.6f}")
        print(f"Std BTB:                  {result.metrics['std_btb']:.6f}")
        print(f"Compile Success:          {result.metrics['compile_success']}")
        print(f"Successful Runs:           {result.metrics['successful_runs']}")
        print(f"Avg Time:                 {result.metrics['avg_time']:.2f}s")

        if "error" in result.artifacts:
            print(f"\nError: {result.artifacts['error']}")
            if "stderr" in result.artifacts:
                print(f"Stderr: {result.artifacts['stderr'][:500]}...")
    else:
        print("Usage: python evaluator.py <path_to_algorithm.rs>")
