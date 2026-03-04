import os
import subprocess
import math
import logging
from typing import List, Dict
import sys

_EXAMPLE_ROOT = os.environ.get("TIG_EVOLVE_ROOT")
if _EXAMPLE_ROOT is None:
    _EXAMPLE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, _EXAMPLE_ROOT)
from tig import build_algorithm, run_test
from skydiscover.evaluation.evaluation_result import EvaluationResult

logger = logging.getLogger("benchmarks.tig_challenges.quadratic_knapsack.evaluator")

NUM_SEEDS = 50
TRACK_ID = "n_items=1000,budget=25"
TIMEOUT = 30


def performance_scale(x: float, max_btb: float) -> float:
    if max_btb <= 0:
        return 0.0

    numerator = math.exp(3000.0 * x) - 1.0
    denominator = math.exp(3000.0 * max_btb) - 1.0

    if denominator == 0.0:
        return 0.0

    return max(0.0, min(numerator / denominator, 1.0))


def calculate_scores(qualities: List[float], times: List[float], memories: List[float]) -> Dict[str, float]:
    MAX_BTB = 0.5
    avg_btb = sum(qualities) / len(qualities)
    if avg_btb < 0:
        performance_score = (0.85 + float(avg_btb)) / 10.0
    else:
        performance_score = 0.085 + avg_btb/MAX_BTB

    eval_time = sum(times)
    avg_time = eval_time / len(times) if times else 0.0

    if eval_time > 0:
        speed_score = max(0.0, min(1.0, 0.1 * math.log10(1500.0 / eval_time)))
    else:
        speed_score = 1.0
    memory = sum(memories)
    combined_score = (performance_score + 0.0*speed_score)

    return {
        "avg_btb": float(avg_btb),
        "combined_score": float(combined_score),
        "performance_score": float(performance_score),
        "eval_time": float(eval_time),
        "avg_time": float(avg_time),
        "speed_score": float(speed_score),
        "memory": float(memory),
    }


def _evaluate(program_path: str) -> EvaluationResult:
    abs_program_path = os.path.abspath(program_path)
    program_dir = os.path.dirname(abs_program_path)

    tig_evolve_dir = _EXAMPLE_ROOT

    original_dir = os.getcwd()
    os.chdir(tig_evolve_dir)

    build_output = ""

    try:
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
                timeout=TIMEOUT,
            )
            build_output = result.stdout
            if result.returncode != 0:
                os.chdir(original_dir)
                return EvaluationResult(
                    metrics={
                        "score": 0.0,
                        "combined_score": 0.0,
                        "compile_success": 0.0,
                        "avg_btb": 0.0,
                        "performance_score": 0.0,
                        "eval_time": 0.0,
                        "avg_time": 0.0,
                        "speed_score": 0.0,
                        "memory": 0.0,
                        "success_rate": 0.0,
                        "complexity": complexity,
                    },
                    artifacts={
                        "error": "Compilation failed",
                        "stage": "compilation",
                        "stderr": result.stderr,
                        "stdout": result.stdout,
                    },
                )
        except subprocess.TimeoutExpired:
            os.chdir(original_dir)
            return EvaluationResult(
                metrics={
                    "score": 0.0,
                    "combined_score": 0.0,
                    "compile_success": 0.0,
                    "avg_btb": 0.0,
                    "performance_score": 0.0,
                    "eval_time": 0.0,
                    "avg_time": 0.0,
                    "speed_score": 0.0,
                    "memory": 0.0,
                    "success_rate": 0.0,
                    "complexity": complexity,
                },
                artifacts={
                    "error": f"Build timeout ({TIMEOUT}s exceeded)",
                    "stage": "compilation",
                },
            )

        qualities = []
        times = []
        memories = []
        successful_runs = 0
        total_runs = NUM_SEEDS

        for seed in range(NUM_SEEDS):
            try:
                quality, time_seconds, memory = run_test(TRACK_ID, seed, timeout=TIMEOUT)
                if quality is not None and time_seconds is not None and memory is not None:
                    qualities.append(float(quality) / 1000000.0)
                    times.append(float(time_seconds))
                    memories.append(float(memory))
                    successful_runs += 1
            except subprocess.TimeoutExpired:
                logger.warning(f"Seed {seed} timed out")
                continue
            except Exception as e:
                logger.warning(f"Seed {seed} failed: {e}")
                continue

        if program_dir in sys.path:
            sys.path.remove(program_dir)

        os.chdir(original_dir)

        success_rate = successful_runs / total_runs if total_runs > 0 else 0.0

        if not qualities:
            return EvaluationResult(
                metrics={
                    "score": 0.0,
                    "combined_score": 0.0,
                    "compile_success": 1.0,
                    "avg_btb": 0.0,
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
                    "build_output": build_output,
                },
            )

        scores = calculate_scores(qualities, times, memories)

        overall_score = scores["combined_score"] * success_rate

        return EvaluationResult(
            metrics={
                "score": float(overall_score),
                "combined_score": float(scores["combined_score"]),
                "compile_success": 1.0,
                "avg_btb": float(scores["avg_btb"]),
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
                "successful_runs": successful_runs,
                "total_runs": total_runs,
                "build_output": build_output,
            },
        )
    except subprocess.TimeoutExpired:
        os.chdir(original_dir)
        return EvaluationResult(
            metrics={
                "score": 0.0,
                "combined_score": 0.0,
                "compile_success": 0.0,
                "avg_btb": 0.0,
                "performance_score": 0.0,
                "eval_time": 0.0,
                "avg_time": 0.0,
                "speed_score": 0.0,
                "memory": 0.0,
                "success_rate": 0.0,
                "complexity": 0.0,
            },
            artifacts={
                "error": "Timeout during evaluation",
                "stage": "evaluation",
            },
        )
    except Exception as e:
        os.chdir(original_dir)
        return EvaluationResult(
            metrics={
                "score": 0.0,
                "combined_score": 0.0,
                "compile_success": 0.0,
                "avg_btb": 0.0,
                "performance_score": 0.0,
                "eval_time": 0.0,
                "avg_time": 0.0,
                "speed_score": 0.0,
                "memory": 0.0,
                "success_rate": 0.0,
                "complexity": 0.0,
            },
            artifacts={
                "error": str(e),
                "type": "evaluation_error",
            },
        )


def evaluate(program_path: str) -> EvaluationResult:
    result = _evaluate(program_path)

    if "error" in result.artifacts:
        logger.error(f"Error evaluating program: {result.artifacts['error']}")
        if "stderr" in result.artifacts:
            logger.error(f"Stderr: {result.artifacts['stderr']}")
        if "stdout" in result.artifacts:
            logger.error(f"Stdout: {result.artifacts['stdout']}")

    return result


if __name__ == "__main__":
    if len(sys.argv) > 1:
        result = evaluate(sys.argv[1])
        print(f"Score: {result.metrics['score']:.6f}")
        print(f"Combined Score: {result.metrics['combined_score']:.6f}")
        print(f"Avg BTB: {result.metrics['avg_btb']:.6f}")
        print(f"Performance: {result.metrics['performance_score']:.6f}")
        print(f"Success Rate: {result.metrics['success_rate']:.2%}")
        print(f"Compile Success: {result.metrics['compile_success']}")
        if "error" in result.artifacts:
            print(f"Error: {result.artifacts['error']}")
