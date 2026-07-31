#!/usr/bin/env python3
"""
Convert a SkyDiscover evox checkpoint to a ShinkaEvolve SQLite database
and launch the ShinkaEvolve visualization UI.

Usage:
    python view_in_shinka.py <skydiscover_output_dir> [--port PORT]

Example:
    python view_in_shinka.py outputs/evox/quadratic_knapsack_0316_1548
    python view_in_shinka.py outputs/evox/quadratic_knapsack_0316_1548 --port 9000
"""

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

SKYDISCOVER_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(SKYDISCOVER_ROOT))

from skydiscover.extras.monitor.viewer import find_checkpoint_dir, load_programs


def _infer_patch_type(prog: dict) -> str:
    """Infer ShinkaEvolve patch_type from SkyDiscover parent_info."""
    parent_info = prog.get("parent_info") or []
    if not parent_info or not parent_info[0]:
        if not prog.get("parent_id"):
            return "initial"
        return "full"
    label = str(parent_info[0]).lower()
    if "different approach" in label or "fundamentally different" in label:
        return "diverge"
    if "refin" in label or "exploit" in label:
        return "refine"
    return "full"


def _infer_patch_name(prog: dict) -> str:
    """Build a short descriptive name for the program node."""
    md = prog.get("metadata") or {}
    changes = md.get("changes", "")
    if changes:
        first_line = changes.split("\n")[0]
        return first_line[:80]
    patch_type = _infer_patch_type(prog)
    return f"{patch_type}_iter{prog.get('iteration_found', 0)}"


def _convert_program(prog: dict, model_name: str = "evox") -> tuple:
    """Convert a SkyDiscover checkpoint program dict to a row tuple
    matching the ShinkaEvolve programs table schema."""
    metrics = prog.get("metrics") or {}
    combined_score = metrics.get("combined_score", 0.0)
    if not isinstance(combined_score, (int, float)):
        combined_score = 0.0

    public_metrics = {k: v for k, v in metrics.items() if k != "combined_score"}
    code = prog.get("solution", "")
    language = prog.get("language", "python")
    if language == "text":
        language = "rust"

    archive_inspiration_ids = prog.get("other_context_ids") or []

    patch_type = _infer_patch_type(prog)
    patch_name = _infer_patch_name(prog)

    md = dict(prog.get("metadata") or {})
    md["patch_type"] = patch_type
    md["patch_name"] = patch_name
    md["model_name"] = model_name
    md["skydiscover_generation"] = prog.get("generation", 0)

    island_idx = (prog.get("metadata") or {}).get("island")

    return (
        prog["id"],                                     # id
        code,                                           # code
        language,                                       # language
        prog.get("parent_id"),                          # parent_id
        json.dumps(archive_inspiration_ids),            # archive_inspiration_ids
        json.dumps([]),                                 # top_k_inspiration_ids
        prog.get("iteration_found", 0),                 # generation
        prog.get("timestamp", 0.0),                     # timestamp
        None,                                           # code_diff
        combined_score,                                 # combined_score
        json.dumps(public_metrics),                     # public_metrics
        json.dumps({}),                                 # private_metrics
        "",                                             # text_feedback
        float(len(code)),                               # complexity (fallback)
        json.dumps([]),                                 # embedding
        json.dumps([]),                                 # embedding_pca_2d
        json.dumps([]),                                 # embedding_pca_3d
        None,                                           # embedding_cluster_id
        0,                                              # correct
        0,                                              # children_count
        json.dumps(md),                                 # metadata
        island_idx,                                     # island_idx
        json.dumps([]),                                 # migration_history
        None,                                           # system_prompt_id
    )


def _detect_model_name(output_path: str) -> str:
    """Try to detect the LLM model name from run logs."""
    logs_dir = os.path.join(output_path, "logs")
    if not os.path.isdir(logs_dir):
        return "evox"
    for fname in sorted(os.listdir(logs_dir)):
        if fname.endswith(".log"):
            try:
                with open(os.path.join(logs_dir, fname)) as f:
                    for line in f:
                        if "LLM:" in line and ("Gemini" in line or "OpenAI" in line):
                            model = line.strip().split("LLM:")[-1].strip()
                            if model:
                                return model
            except Exception:
                pass
    return "evox"


def _create_shinka_db(db_path: str, programs: list, model_name: str = "evox") -> int:
    """Create a ShinkaEvolve-compatible SQLite database from program dicts."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute("PRAGMA journal_mode = WAL;")
    cur.execute("PRAGMA synchronous = NORMAL;")

    cur.execute("""
        CREATE TABLE IF NOT EXISTS programs (
            id TEXT PRIMARY KEY,
            code TEXT NOT NULL,
            language TEXT NOT NULL,
            parent_id TEXT,
            archive_inspiration_ids TEXT,
            top_k_inspiration_ids TEXT,
            generation INTEGER NOT NULL,
            timestamp REAL NOT NULL,
            code_diff TEXT,
            combined_score REAL,
            public_metrics TEXT,
            private_metrics TEXT,
            text_feedback TEXT,
            complexity REAL,
            embedding TEXT,
            embedding_pca_2d TEXT,
            embedding_pca_3d TEXT,
            embedding_cluster_id INTEGER,
            correct BOOLEAN DEFAULT 0,
            children_count INTEGER NOT NULL DEFAULT 0,
            metadata TEXT,
            migration_history TEXT,
            island_idx INTEGER,
            system_prompt_id TEXT
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS archive (
            program_id TEXT PRIMARY KEY,
            FOREIGN KEY (program_id) REFERENCES programs(id) ON DELETE CASCADE
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS metadata_store (
            key TEXT PRIMARY KEY, value TEXT
        )
    """)

    for idx_sql in [
        "CREATE INDEX IF NOT EXISTS idx_programs_generation ON programs(generation)",
        "CREATE INDEX IF NOT EXISTS idx_programs_timestamp ON programs(timestamp)",
        "CREATE INDEX IF NOT EXISTS idx_programs_parent_id ON programs(parent_id)",
        "CREATE INDEX IF NOT EXISTS idx_programs_island_idx ON programs(island_idx)",
    ]:
        cur.execute(idx_sql)

    conn.commit()

    insert_sql = """
        INSERT OR IGNORE INTO programs
           (id, code, language, parent_id, archive_inspiration_ids,
            top_k_inspiration_ids, generation, timestamp, code_diff,
            combined_score, public_metrics, private_metrics,
            text_feedback, complexity, embedding, embedding_pca_2d,
            embedding_pca_3d, embedding_cluster_id, correct,
            children_count, metadata, island_idx, migration_history,
            system_prompt_id)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                   ?, ?, ?, ?, ?, ?, ?)
    """

    count = 0
    parent_counts: dict = {}
    for prog in programs:
        row = _convert_program(prog, model_name=model_name)
        cur.execute(insert_sql, row)
        count += 1
        pid = prog.get("parent_id")
        if pid:
            parent_counts[pid] = parent_counts.get(pid, 0) + 1

    for pid, cnt in parent_counts.items():
        cur.execute(
            "UPDATE programs SET children_count = ? WHERE id = ?",
            (cnt, pid),
        )

    conn.commit()
    conn.close()
    return count


def main():
    parser = argparse.ArgumentParser(
        description="View a SkyDiscover run in the ShinkaEvolve visualization UI",
    )
    parser.add_argument(
        "path",
        help="SkyDiscover output directory (e.g. outputs/evox/quadratic_knapsack_0316_1548)",
    )
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    output_path = os.path.abspath(args.path)
    ckpt_dir = find_checkpoint_dir(output_path)
    if not ckpt_dir:
        print(f"Error: no checkpoint data found in '{output_path}'")
        sys.exit(1)

    print(f"Loading checkpoint: {ckpt_dir}")
    prog_list, best_id, last_iter = load_programs(ckpt_dir)
    if not prog_list:
        print(f"Error: no programs found in '{ckpt_dir}'")
        sys.exit(1)

    print(f"Loaded {len(prog_list)} programs (best={best_id}, last_iter={last_iter})")

    run_name = Path(output_path).name
    tmp_dir = tempfile.mkdtemp(prefix=f"shinka_view_{run_name}_")
    db_path = os.path.join(tmp_dir, "programs.sqlite")

    model_name = _detect_model_name(output_path)
    print(f"Detected model: {model_name}")

    count = _create_shinka_db(db_path, prog_list, model_name=model_name)
    print(f"Created ShinkaEvolve DB with {count} programs: {db_path}")

    shinka_root = "/root/ShinkaEvolve"
    shinka_python = os.path.join(shinka_root, ".venv", "bin", "python")
    if not os.path.exists(shinka_python):
        print(f"Error: ShinkaEvolve venv not found at {shinka_python}")
        print("Create it with: cd /root/ShinkaEvolve && python -m venv .venv && .venv/bin/pip install -e .")
        sys.exit(1)

    print(f"\nLaunching ShinkaEvolve visualization on port {args.port}...")
    print(f"  DB: {db_path}")
    print(f"  Using: {shinka_python}")
    subprocess.run(
        [
            shinka_python, "-m", "shinka.webui.visualization",
            tmp_dir,
            "-p", str(args.port),
            "--db", db_path,
        ],
        cwd=shinka_root,
    )


if __name__ == "__main__":
    main()
