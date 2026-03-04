import os
import subprocess
import math
import logging
from typing import List, Dict, Optional, Tuple
import sys

_EXAMPLE_ROOT = os.environ.get("TIG_EVOLVE_ROOT")
if _EXAMPLE_ROOT is None:
    _EXAMPLE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, _EXAMPLE_ROOT)
from tig import build_algorithm, run_test
from skydiscover.evaluation.evaluation_result import EvaluationResult

logger = logging.getLogger("benchmarks.tig_challenges.job_shop_scheduling.evaluator")

NUM_SEEDS = 50
TRACK_ID = "n=50,s=flow_shop"
TIMEOUT = 60
BUILD_TIMEOUT = 60

CASCADE_STAGE2_SEEDS = 5
CASCADE_STAGE3_SEEDS = NUM_SEEDS

PERFORMANCE_WEIGHT = 1.0
SPEED_WEIGHT = 0.0

BASELINE_BTB = 0.0
TARGET_BTB = 0.05
REFERENCE_TIME = 2.0

_stage_cache: Dict = {}


def calculate_scores(
    qualities: List[float],
    times: List[float],
    memories: List[float],
    successful_runs: int,
    total_runs: int
) -> Dict[str, float]:
    if not qualities:
        return {
            "avg_btb": 0.0,
            "combined_score": 0.0,
            "performance_score": 0.0,
            "speed_score": 0.0,
            "eval_time": 0.0,
            "avg_time": 0.0,
            "memory": 0.0,
        }

    avg_btb = sum(qualities) / len(qualities)
    min_btb = min(qualities)
    max_btb = max(qualities)
    std_btb = (sum((q - avg_btb)**2 for q in qualities) / len(qualities)) ** 0.5

    if avg_btb >= 0:
        performance_score = 0.1 + 0.9 * min(1.0, avg_btb / TARGET_BTB)
    else:
        performance_score = max(0.0, 0.1 + avg_btb)

    sample_confidence = (len(qualities) / NUM_SEEDS) ** 0.5
    variance_penalty = min(0.1, std_btb * 0.5) * sample_confidence
    performance_score = avg_btb

    eval_time = sum(times)
    avg_time = eval_time / len(times)

    if avg_btb < 0:
        speed_score = 0.0
    elif avg_time > 0:
        log_ratio = math.log10(REFERENCE_TIME / avg_time)
        speed_score = 0.5 + 0.281 * log_ratio
        speed_score = max(0.0, min(1.0, speed_score))
    else:
        speed_score = 1.0

    success_rate = successful_runs / total_runs if total_runs > 0 else 0.0
    success_penalty = (1.0 - success_rate) * 0.2

    combined_score = (
        PERFORMANCE_WEIGHT * performance_score +
        SPEED_WEIGHT * speed_score
    ) * (1.0 - success_penalty)

    avg_memory = sum(memories) / len(memories)

    return {
        "avg_btb": float(avg_btb),
        "min_btb": float(min_btb),
        "max_btb": float(max_btb),
        "std_btb": float(std_btb),
        "combined_score": float(combined_score),
        "performance_score": float(performance_score),
        "speed_score": float(speed_score),
        "eval_time": float(eval_time),
        "avg_time": float(avg_time),
        "memory": float(avg_memory),
    }


def build_algorithm_code(program_path: str, tig_evolve_dir: str) -> Tuple[bool, str, str, float]:
    abs_program_path = os.path.abspath(program_path)

    with open(abs_program_path, "r") as src:
        content = src.read()

    algo_path = os.path.join(tig_evolve_dir, "algo-runner/src/algorithm/mod.rs")
    with open(algo_path, "w") as f:
        f.write(content)

    complexity = len(content) / 10000.0

    try:
        result = subprocess.run(
            ["cargo", "build", "--release"],
            cwd=os.path.join(tig_evolve_dir, "algo-runner"),
            capture_output=True,
            text=True,
            timeout=BUILD_TIMEOUT,
        )
        return (result.returncode == 0, result.stdout, result.stderr, complexity)
    except subprocess.TimeoutExpired:
        return (False, "", f"Build timeout ({BUILD_TIMEOUT}s exceeded)", complexity)
    except Exception as e:
        return (False, "", str(e), complexity)


def run_seeds_batch(
    num_seeds: int,
    timeout: float,
    start_seed: int = 0,
) -> Tuple[List[float], List[float], List[float], int]:
    qualities = []
    times = []
    memories = []
    successful_runs = 0

    for seed in range(start_seed, start_seed + num_seeds):
        try:
            quality, time_seconds, memory = run_test(TRACK_ID, seed, timeout=timeout)
            if quality is not None and time_seconds is not None and memory is not None:
                qualities.append(float(quality) / 1_000_000.0)
                times.append(float(time_seconds))
                memories.append(float(memory))
                successful_runs += 1
        except subprocess.TimeoutExpired:
            logger.warning(f"Seed {seed} timed out")
        except Exception as e:
            logger.warning(f"Seed {seed} failed: {e}")

    return qualities, times, memories, successful_runs


def _make_error_result(error: str, stage: str, complexity: float = 0.0, **extra_artifacts) -> EvaluationResult:
    return EvaluationResult(
        metrics={
            "score": 0.0,
            "combined_score": 0.0,
            "compile_success": 0.0 if stage == "compilation" else 1.0,
            "avg_btb": 0.0,
            "min_btb": 0.0,
            "max_btb": 0.0,
            "std_btb": 0.0,
            "performance_score": 0.0,
            "eval_time": 0.0,
            "avg_time": 0.0,
            "speed_score": 0.0,
            "memory": 0.0,
            "success_rate": 0.0,
            "complexity": complexity,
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
    memories = _stage_cache["memories"]
    successful_runs = _stage_cache["successful_runs"]
    total_runs = _stage_cache["total_runs"]
    complexity = _stage_cache["complexity"]
    build_stdout = _stage_cache["build_stdout"]

    success_rate = successful_runs / total_runs if total_runs > 0 else 0.0

    if not qualities:
        return EvaluationResult(
            metrics={
                "score": 0.0,
                "combined_score": 0.0,
                "compile_success": 1.0,
                "avg_btb": 0.0,
                "min_btb": 0.0,
                "max_btb": 0.0,
                "std_btb": 0.0,
                "performance_score": 0.0,
                "eval_time": 0.0,
                "avg_time": 0.0,
                "speed_score": 0.0,
                "memory": 0.0,
                "success_rate": 0.0,
                "complexity": complexity,
            },
            artifacts={
                "error": "No successful evaluations",
                "stage": "runtime",
                "successful_runs": 0,
                "total_runs": total_runs,
                "build_output": build_stdout,
            },
        )

    scores = calculate_scores(qualities, times, memories, successful_runs, total_runs)

    return EvaluationResult(
        metrics={
            "score": float(scores["combined_score"]),
            "combined_score": float(scores["combined_score"]),
            "compile_success": 1.0,
            "avg_btb": float(scores["avg_btb"]),
            "min_btb": float(scores.get("min_btb", scores["avg_btb"])),
            "max_btb": float(scores.get("max_btb", scores["avg_btb"])),
            "std_btb": float(scores.get("std_btb", 0.0)),
            "performance_score": float(scores["performance_score"]),
            "eval_time": float(scores["eval_time"]),
            "avg_time": float(scores["avg_time"]),
            "speed_score": float(scores["speed_score"]),
            "memory": float(scores["memory"]),
            "success_rate": float(success_rate),
            "complexity": float(complexity),
        },
        artifacts={
            "btb_values": qualities,
            "time_values": times,
            "successful_runs": successful_runs,
            "total_runs": total_runs,
            "build_output": build_stdout,
        },
    )


def _run_additional_seeds(start_seed: int, count: int) -> None:
    tig_evolve_dir = _stage_cache["tig_evolve_dir"]
    original_dir = os.getcwd()
    os.chdir(tig_evolve_dir)
    try:
        q, t, m, s = run_seeds_batch(count, TIMEOUT, start_seed=start_seed)
        _stage_cache["qualities"].extend(q)
        _stage_cache["times"].extend(t)
        _stage_cache["memories"].extend(m)
        _stage_cache["successful_runs"] += s
        _stage_cache["total_runs"] += count
    finally:
        os.chdir(original_dir)


def _log_result(result: EvaluationResult) -> None:
    if "error" in result.artifacts:
        logger.error(f"Evaluation error: {result.artifacts['error']}")
        if "stderr" in result.artifacts:
            stderr = result.artifacts['stderr']
            if len(stderr) > 2000:
                stderr = stderr[:1000] + "\n...[truncated]...\n" + stderr[-1000:]
            logger.error(f"Stderr:\n{stderr}")
    else:
        logger.info(
            f"Evaluation complete: combined={result.metrics['combined_score']:.4f}, "
            f"perf={result.metrics['performance_score']:.4f}, "
            f"speed={result.metrics['speed_score']:.4f}, "
            f"avg_btb={result.metrics['avg_btb']:.6f}, "
            f"std_btb={result.metrics.get('std_btb', 0.0):.6f}"
        )


def evaluate_stage1(program_path: str) -> EvaluationResult:
    _stage_cache.clear()

    tig_evolve_dir = _EXAMPLE_ROOT
    original_dir = os.getcwd()
    os.chdir(tig_evolve_dir)

    try:
        build_success, build_stdout, build_stderr, complexity = build_algorithm_code(
            program_path, tig_evolve_dir
        )

        _stage_cache.update({
            "tig_evolve_dir": tig_evolve_dir,
            "build_stdout": build_stdout,
            "complexity": complexity,
            "qualities": [],
            "times": [],
            "memories": [],
            "successful_runs": 0,
            "total_runs": 0,
        })

        if not build_success:
            logger.info("Stage 1 (compile): FAILED")
            return _make_error_result(
                "Compilation failed", "compilation", complexity,
                stderr=build_stderr, stdout=build_stdout,
            )
    finally:
        os.chdir(original_dir)

    logger.info("Stage 1 (compile): SUCCESS")
    return EvaluationResult(
        metrics={
            "combined_score": 0.001,
            "compile_success": 1.0,
            "performance_score": 0.0,
            "speed_score": 0.0,
            "avg_btb": 0.0,
            "min_btb": 0.0,
            "max_btb": 0.0,
            "std_btb": 0.0,
            "eval_time": 0.0,
            "avg_time": 0.0,
            "memory": 0.0,
            "success_rate": 0.0,
            "complexity": complexity,
        },
        artifacts={
            "stage": "compilation",
            "build_output": build_stdout,
        },
    )


def evaluate_stage2(program_path: str) -> EvaluationResult:
    if not _stage_cache:
        return evaluate(program_path)

    _run_additional_seeds(0, CASCADE_STAGE2_SEEDS)

    logger.info(f"Stage 2 (quick seeds) complete: {_stage_cache['total_runs']} seeds, "
                f"avg_btb={sum(_stage_cache['qualities']) / max(len(_stage_cache['qualities']), 1):.6f}")

    result = _make_result_from_accumulated()
    _log_result(result)
    return result


def evaluate_stage3(program_path: str) -> EvaluationResult:
    if not _stage_cache:
        return evaluate(program_path)

    already_run = _stage_cache["total_runs"]
    seeds_to_run = CASCADE_STAGE3_SEEDS - already_run
    if seeds_to_run > 0:
        _run_additional_seeds(already_run, seeds_to_run)

    logger.info(f"Stage 3 (full) complete: {_stage_cache['total_runs']} total seeds, "
                f"avg_btb={sum(_stage_cache['qualities']) / max(len(_stage_cache['qualities']), 1):.6f}")

    result = _make_result_from_accumulated()
    _log_result(result)
    return result


def evaluate(program_path: str) -> EvaluationResult:
    tig_evolve_dir = _EXAMPLE_ROOT
    original_dir = os.getcwd()
    os.chdir(tig_evolve_dir)

    try:
        build_success, build_stdout, build_stderr, complexity = build_algorithm_code(
            program_path, tig_evolve_dir
        )

        if not build_success:
            return _make_error_result(
                "Compilation failed", "compilation", complexity,
                stderr=build_stderr, stdout=build_stdout,
            )

        qualities, times, memories, successful_runs = run_seeds_batch(NUM_SEEDS, TIMEOUT)
        total_runs = NUM_SEEDS
        success_rate = successful_runs / total_runs if total_runs > 0 else 0.0

        if not qualities:
            return EvaluationResult(
                metrics={
                    "score": 0.0,
                    "combined_score": 0.0,
                    "compile_success": 1.0,
                    "avg_btb": 0.0,
                    "min_btb": 0.0,
                    "max_btb": 0.0,
                    "std_btb": 0.0,
                    "performance_score": 0.0,
                    "eval_time": 0.0,
                    "avg_time": 0.0,
                    "speed_score": 0.0,
                    "memory": 0.0,
                    "success_rate": 0.0,
                    "complexity": complexity,
                },
                artifacts={
                    "error": "No successful evaluations",
                    "stage": "runtime",
                    "successful_runs": 0,
                    "total_runs": total_runs,
                    "build_output": build_stdout,
                },
            )

        scores = calculate_scores(qualities, times, memories, successful_runs, total_runs)

        result = EvaluationResult(
            metrics={
                "score": float(scores["combined_score"]),
                "combined_score": float(scores["combined_score"]),
                "compile_success": 1.0,
                "avg_btb": float(scores["avg_btb"]),
                "min_btb": float(scores.get("min_btb", scores["avg_btb"])),
                "max_btb": float(scores.get("max_btb", scores["avg_btb"])),
                "std_btb": float(scores.get("std_btb", 0.0)),
                "performance_score": float(scores["performance_score"]),
                "eval_time": float(scores["eval_time"]),
                "avg_time": float(scores["avg_time"]),
                "speed_score": float(scores["speed_score"]),
                "memory": float(scores["memory"]),
                "success_rate": float(success_rate),
                "complexity": float(complexity),
            },
            artifacts={
                "btb_values": qualities,
                "time_values": times,
                "successful_runs": successful_runs,
                "total_runs": total_runs,
                "build_output": build_stdout,
            },
        )

        _log_result(result)
        return result

    except Exception as e:
        logger.exception(f"Unexpected error during evaluation: {e}")
        return _make_error_result(str(e), "evaluation")
    finally:
        os.chdir(original_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    if len(sys.argv) > 1:
        result = evaluate(sys.argv[1])

        print("\n" + "="*60)
        print("EVALUATION RESULTS")
        print("="*60)
        print(f"Combined Score:    {result.metrics['combined_score']:.6f}")
        print(f"Performance Score: {result.metrics['performance_score']:.6f}")
        print(f"Speed Score:       {result.metrics['speed_score']:.6f}")
        print("-"*60)
        print(f"Avg BTB:           {result.metrics['avg_btb']:.6f}")
        print(f"Min BTB:           {result.metrics.get('min_btb', 'N/A')}")
        print(f"Max BTB:           {result.metrics.get('max_btb', 'N/A')}")
        print(f"Std BTB:           {result.metrics.get('std_btb', 'N/A')}")
        print("-"*60)
        print(f"Eval Time:         {result.metrics['eval_time']:.2f}s")
        print(f"Avg Time:          {result.metrics['avg_time']:.2f}s")
        print(f"Memory:            {result.metrics['memory']:.0f}")
        print("-"*60)
        print(f"Success Rate:      {result.metrics['success_rate']:.2%}")
        print(f"Compile Success:   {result.metrics['compile_success']}")
        print(f"Complexity:        {result.metrics['complexity']:.2f}")
        print("="*60)

        if "error" in result.artifacts:
            print(f"\nError: {result.artifacts['error']}")
            if "stderr" in result.artifacts:
                print(f"Stderr: {result.artifacts['stderr'][:500]}...")
    else:
        print("Usage: python evaluator.py <path_to_algorithm.rs>")
