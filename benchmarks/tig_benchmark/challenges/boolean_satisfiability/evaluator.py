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

logger = logging.getLogger("benchmarks.tig_challenges.boolean_satisfiability.evaluator")

NUM_SEEDS = 10
TRACK_ID = "n_vars=500,ratio=4200"
TIMEOUT = 180


def calculate_scores(qualities, times, memories):
    MAX_BTB = 1.0
    avg_btb = sum(qualities) / len(qualities)
    performance_score = avg_btb / MAX_BTB

    eval_time = sum(times)
    avg_time = eval_time / len(times) if times else 0.0
    if eval_time > 0:
        speed_score = max(0.0, min(1.0, 0.1 * math.log10(1800.0 / eval_time)))
    else:
        speed_score = 1.0
    memory = sum(memories)
    if performance_score == 1.0:
        combined_score = (0.5 * performance_score + 0.5 * speed_score)
    else:
        combined_score = 0.5 * performance_score

    return {
        "avg_btb": float(avg_btb),
        "combined_score": float(combined_score),
        "performance_score": float(performance_score),
        "eval_time": float(eval_time),
        "avg_time": float(avg_time),
        "speed_score": float(speed_score),
        "memory": float(memory),
    }


def _evaluate(program_path):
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
                    "error": "Build timeout (%ds exceeded)" % TIMEOUT,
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
                logger.warning("Seed %d timed out", seed)
                continue
            except Exception as e:
                logger.warning("Seed %d failed: %s", seed, e)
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


def evaluate(program_path):
    result = _evaluate(program_path)

    if "error" in result.artifacts:
        logger.error("Error evaluating program: %s", result.artifacts['error'])
        if "stderr" in result.artifacts:
            logger.error("Stderr: %s", result.artifacts['stderr'])
        if "stdout" in result.artifacts:
            logger.error("Stdout: %s", result.artifacts['stdout'])

    return result


if __name__ == "__main__":
    if len(sys.argv) > 1:
        result = evaluate(sys.argv[1])
        print("Score: %.6f" % result.metrics['score'])
        print("Combined Score: %.6f" % result.metrics['combined_score'])
        print("Avg BTB: %.6f" % result.metrics['avg_btb'])
        print("Performance: %.6f" % result.metrics['performance_score'])
        print("Success Rate: %.2f%%" % (result.metrics['success_rate'] * 100))
        print("Compile Success: %s" % result.metrics['compile_success'])
        if "error" in result.artifacts:
            print("Error: %s" % result.artifacts['error'])
