import os
import re
import subprocess
import tempfile
import logging
from typing import List, Dict, Tuple, Optional
import sys

_EXAMPLE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, _EXAMPLE_ROOT)
from skydiscover.evaluation.evaluation_result import EvaluationResult

logger = logging.getLogger("benchmarks.tig_benchmark.quadratic_knapsack.evaluator")

# Tracks evaluated every iteration: (track_id_str, short_label_for_metric_keys)
TRACKS = [
    ("n_items=1000,budget=5",  "1000_5"),
    ("n_items=1000,budget=10", "1000_10"),
    ("n_items=1000,budget=25", "1000_25"),
    ("n_items=5000,budget=10", "5000_10"),
    ("n_items=5000,budget=25", "5000_25"),
]

TIMEOUT = 20
BUILD_TIMEOUT = 100

# Fixed seeds used every iteration (same seeds → deterministic comparisons)
ALL_SEEDS = list(range(5))  # seeds 0–24 per track

FAILURE_SCORE = -1_000_000.0

_stage_cache: Dict = {}
_parent_metrics: Dict = {}
_initial_quality_metrics: Dict = {}


def set_parent_metrics(metrics: dict) -> None:
    """Supply the current parent's metrics so the gate can compare aggregate time."""
    global _parent_metrics
    _parent_metrics = dict(metrics) if metrics else {}


def set_initial_metrics(metrics: dict) -> None:
    """Supply the initial program's metrics to fix the per-track quality floor for the run.

    Called once at startup. quality_{label} values become hard lower bounds for all children.
    """
    global _initial_quality_metrics
    _initial_quality_metrics = dict(metrics) if metrics else {}


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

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
            capture_output=True, text=True, timeout=BUILD_TIMEOUT,
        )
        return (result.returncode == 0, result.stderr)
    except subprocess.TimeoutExpired:
        return (False, f"Build timeout ({BUILD_TIMEOUT}s exceeded)")
    except Exception as e:
        return (False, str(e))


# ---------------------------------------------------------------------------
# Seed execution
# ---------------------------------------------------------------------------

def run_seed(
    seed: int,
    track_id: str,
    runner_dir: str,
    profile_path: Optional[str] = None,
) -> Tuple[Optional[float], Optional[float]]:
    """Run one seed on one track. Returns (quality, elapsed_seconds) or (None, elapsed)."""
    with tempfile.NamedTemporaryFile(suffix=".solution") as solution_file:
        solve_cmd = [
            "target/release/algo-runner", "solve",
            track_id, str(seed), solution_file.name,
        ]

        run_timeout = TIMEOUT
        if profile_path is not None:
            solve_cmd += [
                "--profile-output", profile_path,
                "--profile-time", str(TIMEOUT),
            ]
            run_timeout = TIMEOUT + 5  # grace period for binary to write profile and exit

        elapsed: Optional[float] = None
        try:
            result = subprocess.run(
                solve_cmd, capture_output=True, text=True,
                timeout=run_timeout, cwd=runner_dir,
            )
            for line in result.stdout.strip().split("\n"):
                if line.startswith("Time:"):
                    elapsed = float(line.split(":")[1].strip())
        except subprocess.TimeoutExpired:
            elapsed = float(TIMEOUT)

        try:
            if os.path.getsize(solution_file.name) == 0:
                return None, elapsed
        except OSError:
            return None, elapsed

        eval_cmd = [
            "target/release/algo-runner", "eval",
            track_id, str(seed), solution_file.name,
        ]
        try:
            eval_result = subprocess.run(
                eval_cmd, capture_output=True, text=True,
                timeout=TIMEOUT, cwd=runner_dir,
            )
            if eval_result.returncode != 0:
                return None, elapsed
            for line in eval_result.stdout.strip().split("\n"):
                if line.startswith("Quality:"):
                    quality = float(line.split(":")[1].strip()) / 1_000_000.0
                    return quality, elapsed
        except Exception as e:
            logger.warning(f"Track {track_id} seed {seed} eval failed: {e}")
            return None, elapsed

    return None, elapsed


def _run_track_seeds(
    seeds: List[int],
    track_id: str,
    label: str,
    runner_dir: str,
    profile_tmpdir: Optional[str] = None,
) -> Tuple[List[float], List[float], int]:
    """Run seeds for one track. Profiles seed 0 when profile_tmpdir is given."""
    qualities: List[float] = []
    times: List[float] = []
    successful_runs = 0

    profile_seed = seeds[0] if profile_tmpdir is not None and seeds else None

    for seed in seeds:
        profile_path = None
        if profile_tmpdir is not None and profile_seed is not None and seed == profile_seed:
            profile_path = os.path.join(profile_tmpdir, f"cpu_profile_{label}.txt")

        quality, elapsed = run_seed(seed, track_id, runner_dir, profile_path=profile_path)
        if quality is not None and elapsed is not None:
            qualities.append(quality)
            times.append(elapsed)
            successful_runs += 1
        else:
            logger.warning(f"Track {label} seed {seed} produced no solution")

    return qualities, times, successful_runs


# ---------------------------------------------------------------------------
# CPU profile filtering
# ---------------------------------------------------------------------------

def _filter_cpu_profile(raw_text: str, min_pct: float = 0.5) -> str:
    """Strip function lines below min_pct%; pass header/separator lines through unchanged."""
    lines = raw_text.strip().split("\n")
    out = []
    for line in lines:
        m = re.match(r"\s+([\d.]+)%\s+(\S.*)", line)
        if m:
            if float(m.group(1)) >= min_pct:
                out.append(line)
        else:
            out.append(line)
    return "\n".join(out)


def _build_cpu_profile_section(profile_tmpdirs: Dict[str, str]) -> str:
    """Assemble CPU profiles from all 5 tracks into a single feedback section."""
    parts = []
    for track_id, label in TRACKS:
        tmpdir = profile_tmpdirs.get(label)
        if tmpdir is None:
            continue
        cpu_path = os.path.join(tmpdir, f"cpu_profile_{label}.txt")
        if not os.path.exists(cpu_path):
            continue
        with open(cpu_path) as f:
            raw = f.read().strip()
        if not raw:
            continue
        filtered = _filter_cpu_profile(raw, min_pct=0.5)
        parts.append(f"Track {track_id}:\n{filtered}")

    if not parts:
        return ""

    return (
        "\n\n### CPU Profile\n\n"
        "CPU usage breakdown by track (seed 0, functions ≥0.5% CPU):\n\n"
        + "\n\n".join(parts)
    )


# ---------------------------------------------------------------------------
# Result helpers
# ---------------------------------------------------------------------------

def _make_failure_result(
    compile_failure: bool,
    success_failure: bool,
    stderr: str = "",
) -> EvaluationResult:
    return EvaluationResult(
        metrics={
            "combined_score": FAILURE_SCORE,
            "program_successfully_compiles": 0.0 if compile_failure else 1.0,
            "produces_valid_solutions": 0.0 if (compile_failure or success_failure) else 1.0,
            "rejected_compile_error": 1.0 if compile_failure else 0.0,
            "rejected_invalid_solution": 1.0 if (not compile_failure and success_failure) else 0.0,
            "rejected_quality_floor": 0.0,
            "rejected_time_gate": 0.0,
        },
        artifacts={"stderr": stderr} if stderr else {},
    )


def _make_result(per_track: Dict[str, Dict]) -> EvaluationResult:
    """Build result from per-track data.

    combined_score = -(avg elapsed seconds across all seeds and tracks).
    Higher combined_score means the algorithm terminates faster.
    """
    all_times: List[float] = []
    all_qualities: List[float] = []
    metrics: Dict = {
        "program_successfully_compiles": 1.0,
        "produces_valid_solutions": 1.0,
    }

    for _, label in TRACKS:
        data = per_track.get(label, {})
        qualities = data.get("qualities", [])
        times = data.get("times", [])

        if qualities:
            metrics[f"quality_{label}"] = float(sum(qualities) / len(qualities))
            all_qualities.extend(qualities)
        if times:
            metrics[f"time_{label}"] = float(sum(times) / len(times))
            all_times.extend(times)

        if data.get("has_failures"):
            metrics["produces_valid_solutions"] = 0.0

    if not all_times:
        return _make_failure_result(compile_failure=False, success_failure=True)

    avg_time = sum(all_times) / len(all_times)
    metrics["combined_score"] = float(-avg_time)
    if all_qualities:
        metrics["avg_quality"] = float(sum(all_qualities) / len(all_qualities))

    metrics["rejected_compile_error"] = 0.0
    metrics["rejected_invalid_solution"] = 0.0
    metrics["rejected_quality_floor"] = 0.0
    metrics["rejected_time_gate"] = 0.0

    logger.info(
        f"Evaluation complete: combined_score={metrics['combined_score']:.4f} "
        f"(avg time {avg_time:.2f}s, avg quality {metrics.get('avg_quality', float('nan')):.4f})"
    )
    return EvaluationResult(metrics=metrics)


def _check_gate(per_track: Dict[str, Dict]) -> Tuple[Optional[str], Optional[str]]:
    """Gate check after running all seeds.

    Returns (None, None) if the child passes, or (reason_message, category) on failure.
    category is one of: "quality_floor", "time_gate".

    Two conditions (each skipped if the relevant globals are empty):
      1. Per-track avg quality >= initial program's quality_{label} (fixed floor).
      2. Aggregate avg time < parent's avg time (strict improvement required).
    """
    # 1. Per-track quality vs initial program floor
    if _initial_quality_metrics:
        for _, label in TRACKS:
            qualities = per_track.get(label, {}).get("qualities", [])
            if not qualities:
                continue
            avg_quality = sum(qualities) / len(qualities)
            floor = _initial_quality_metrics.get(f"quality_{label}")
            if floor is not None and avg_quality < floor:
                return (
                    f"Track {label}: quality {avg_quality:.6f} below initial floor {floor:.6f}",
                    "quality_floor",
                )

    # 2. Aggregate time must be strictly less than parent's
    if _parent_metrics:
        parent_score = _parent_metrics.get("combined_score")
        if parent_score is not None:
            parent_avg_time = -parent_score
            all_times: List[float] = []
            for _, label in TRACKS:
                all_times.extend(per_track.get(label, {}).get("times", []))
            if all_times:
                avg_time = sum(all_times) / len(all_times)
                if avg_time >= parent_avg_time:
                    return (
                        f"Time {avg_time:.4f}s >= parent {parent_avg_time:.4f}s — no improvement",
                        "time_gate",
                    )

    return None, None


# ---------------------------------------------------------------------------
# Cascade stages
# ---------------------------------------------------------------------------

def evaluate_stage1(program_path: str) -> EvaluationResult:
    _stage_cache.clear()

    tig_evolve_dir = _EXAMPLE_ROOT
    original_dir = os.getcwd()
    os.chdir(tig_evolve_dir)

    try:
        build_success, build_stderr = build_algorithm_code(program_path, tig_evolve_dir)

        # One persistent tempdir per track for CPU profile files (kept alive via _stage_cache)
        profile_tmpdir_objs = {label: tempfile.TemporaryDirectory() for _, label in TRACKS}
        _stage_cache.update({
            "tig_evolve_dir": tig_evolve_dir,
            "per_track": {
                label: {"qualities": [], "times": [], "has_failures": False}
                for _, label in TRACKS
            },
            "_profile_tmpdir_objs": profile_tmpdir_objs,
            "profile_tmpdirs": {label: td.name for label, td in profile_tmpdir_objs.items()},
        })

        if not build_success:
            logger.info("Stage 1 (compile): FAILED")
            return _make_failure_result(compile_failure=True, success_failure=False, stderr=build_stderr)
    finally:
        os.chdir(original_dir)

    logger.info("Stage 1 (compile): SUCCESS")
    # Placeholder score — only needs to pass the cascade threshold (>= 0) to reach stage 2
    return EvaluationResult(
        metrics={
            "combined_score": 0.0,
            "program_successfully_compiles": 1.0,
            "produces_valid_solutions": 1.0,
        },
    )


def evaluate_stage2(program_path: str) -> EvaluationResult:
    """Full evaluation across all 5 tracks × 25 seeds.

    Rejects if any seed produces no solution, if per-track quality falls below
    the initial program's floor, or if aggregate time does not strictly improve
    on the parent.
    """
    if not _stage_cache:
        return evaluate(program_path)

    tig_evolve_dir = _stage_cache["tig_evolve_dir"]
    runner_dir = os.path.join(tig_evolve_dir, "algo-runner")
    per_track = _stage_cache["per_track"]
    profile_tmpdirs = _stage_cache.get("profile_tmpdirs", {})

    original_dir = os.getcwd()
    os.chdir(tig_evolve_dir)

    try:
        for track_id, label in TRACKS:
            q, t, s = _run_track_seeds(
                ALL_SEEDS, track_id, label, runner_dir,
                profile_tmpdir=profile_tmpdirs.get(label),
            )
            per_track[label]["qualities"].extend(q)
            per_track[label]["times"].extend(t)
            if s < len(ALL_SEEDS):
                per_track[label]["has_failures"] = True

        # Any seed failed to produce a solution → reject
        for _, label in TRACKS:
            if per_track[label]["has_failures"]:
                logger.info(f"Stage 2: track {label} has invalid seeds — rejecting")
                return _make_failure_result(compile_failure=False, success_failure=True)

        # Quality floor + strict time improvement
        failure_reason, failure_category = _check_gate(per_track)
        if failure_reason:
            logger.info(f"Stage 2: gate failed — {failure_reason}")
            return EvaluationResult(
                metrics={
                    "combined_score": FAILURE_SCORE,
                    "program_successfully_compiles": 1.0,
                    "produces_valid_solutions": 1.0,
                    "rejected_compile_error": 0.0,
                    "rejected_invalid_solution": 0.0,
                    "rejected_quality_floor": 1.0 if failure_category == "quality_floor" else 0.0,
                    "rejected_time_gate": 1.0 if failure_category == "time_gate" else 0.0,
                },
            )

        result = _make_result(per_track)

        cpu_section = _build_cpu_profile_section(profile_tmpdirs)
        if cpu_section:
            result.artifacts["feedback"] = cpu_section

        return result

    finally:
        os.chdir(original_dir)


# ---------------------------------------------------------------------------
# Non-cascade fallback (used for initial program evaluation and CLI)
# ---------------------------------------------------------------------------

def evaluate(program_path: str) -> EvaluationResult:
    tig_evolve_dir = _EXAMPLE_ROOT
    original_dir = os.getcwd()
    os.chdir(tig_evolve_dir)

    try:
        build_success, build_stderr = build_algorithm_code(program_path, tig_evolve_dir)
        if not build_success:
            return _make_failure_result(compile_failure=True, success_failure=False, stderr=build_stderr)

        runner_dir = os.path.join(tig_evolve_dir, "algo-runner")
        per_track = {
            label: {"qualities": [], "times": [], "has_failures": False}
            for _, label in TRACKS
        }

        with tempfile.TemporaryDirectory() as profile_tmpdir:
            for track_id, label in TRACKS:
                q, t, s = _run_track_seeds(
                    ALL_SEEDS, track_id, label, runner_dir,
                    profile_tmpdir=profile_tmpdir,
                )
                per_track[label]["qualities"] = q
                per_track[label]["times"] = t
                per_track[label]["has_failures"] = s < len(ALL_SEEDS)

            result = _make_result(per_track)
            cpu_section = _build_cpu_profile_section({label: profile_tmpdir for _, label in TRACKS})
            if cpu_section:
                result.artifacts["feedback"] = cpu_section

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

        print("\n" + "=" * 60)
        print("EVALUATION RESULTS")
        print("=" * 60)
        print(f"combined_score:  {result.metrics['combined_score']:.4f}  "
              f"(= -avg_seconds; higher = faster)")
        print(f"avg time:        {-result.metrics['combined_score']:.2f}s")
        print()
        for _, label in TRACKS:
            q = result.metrics.get(f"quality_{label}")
            t = result.metrics.get(f"time_{label}")
            q_str = f"{q:.6f}" if isinstance(q, float) else "N/A"
            t_str = f"{t:.2f}s" if isinstance(t, float) else "N/A"
            print(f"  track {label:<8}: quality={q_str}  time={t_str}")
        print("=" * 60)

        if "stderr" in result.artifacts:
            print(f"\nStderr: {result.artifacts['stderr'][:500]}")
    else:
        print("Usage: python evaluator.py <path_to_algorithm.rs>")
