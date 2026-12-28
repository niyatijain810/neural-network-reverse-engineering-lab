"""SQLite persistence for behaviours, runs, circuits, and claims."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parents[1]


def get_db_path() -> Path:
    env_path = os.environ.get("LAB_DB_PATH")
    if env_path:
        return Path(env_path)
    return REPO_ROOT / "artifacts" / "lab.sqlite"


def get_artifacts_dir() -> Path:
    env_dir = os.environ.get("LAB_ARTIFACTS_DIR")
    if env_dir:
        return Path(env_dir)
    return REPO_ROOT / "artifacts"


@contextmanager
def connect_db() -> Iterator[sqlite3.Connection]:
    db_path = get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with connect_db() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS behaviours (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                model_id TEXT NOT NULL,
                clean_target TEXT NOT NULL,
                corrupted_target TEXT NOT NULL,
                metric TEXT NOT NULL,
                pairs_json TEXT NOT NULL,
                data_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                behaviour_id TEXT,
                run_type TEXT NOT NULL,
                model_id TEXT NOT NULL,
                status TEXT NOT NULL,
                evidence_level TEXT NOT NULL,
                config_json TEXT NOT NULL,
                metrics_json TEXT NOT NULL,
                artifact_path TEXT,
                data_hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                completed_at TEXT,
                error TEXT
            );

            CREATE TABLE IF NOT EXISTS circuits (
                id TEXT PRIMARY KEY,
                behaviour_id TEXT NOT NULL,
                name TEXT NOT NULL,
                components_json TEXT NOT NULL,
                edges_json TEXT NOT NULL,
                evidence_level TEXT NOT NULL,
                verification_json TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS claims (
                id TEXT PRIMARY KEY,
                subject_id TEXT NOT NULL,
                subject_kind TEXT NOT NULL,
                evidence_level TEXT NOT NULL,
                supporting_run_ids_json TEXT NOT NULL,
                summary TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )


def save_behaviour(row: dict[str, Any]) -> None:
    with connect_db() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO behaviours
            (id, name, model_id, clean_target, corrupted_target, metric, pairs_json, data_hash, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["id"],
                row["name"],
                row["model_id"],
                row["clean_target"],
                row["corrupted_target"],
                row["metric"],
                json.dumps(row["pairs_by_tier"]),
                row["data_hash"],
                row["created_at"],
            ),
        )


def list_behaviours() -> list[dict[str, Any]]:
    with connect_db() as conn:
        rows = conn.execute("SELECT * FROM behaviours ORDER BY created_at DESC").fetchall()
    return [_row_to_behaviour(r) for r in rows]


def get_behaviour(behaviour_id: str) -> dict[str, Any] | None:
    with connect_db() as conn:
        row = conn.execute("SELECT * FROM behaviours WHERE id = ?", (behaviour_id,)).fetchone()
    return _row_to_behaviour(row) if row is not None else None


def _row_to_behaviour(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "name": row["name"],
        "model_id": row["model_id"],
        "clean_target": row["clean_target"],
        "corrupted_target": row["corrupted_target"],
        "metric": row["metric"],
        "pairs_by_tier": json.loads(row["pairs_json"]),
        "data_hash": row["data_hash"],
        "created_at": row["created_at"],
    }


def upsert_run(row: dict[str, Any]) -> None:
    with connect_db() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO runs
            (run_id, behaviour_id, run_type, model_id, status, evidence_level,
             config_json, metrics_json, artifact_path, data_hash, created_at, completed_at, error)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["run_id"],
                row.get("behaviour_id"),
                row["run_type"],
                row["model_id"],
                row["status"],
                row["evidence_level"],
                json.dumps(row.get("config", {})),
                json.dumps(row.get("metrics", {})),
                row.get("artifact_path"),
                row["data_hash"],
                row["created_at"],
                row.get("completed_at"),
                row.get("error"),
            ),
        )


def get_run(run_id: str) -> dict[str, Any] | None:
    with connect_db() as conn:
        row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    return _row_to_run(row) if row is not None else None


def list_runs_for_behaviour(behaviour_id: str) -> list[dict[str, Any]]:
    with connect_db() as conn:
        rows = conn.execute(
            "SELECT * FROM runs WHERE behaviour_id = ? ORDER BY created_at DESC",
            (behaviour_id,),
        ).fetchall()
    return [_row_to_run(r) for r in rows]


def _row_to_run(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "run_id": row["run_id"],
        "behaviour_id": row["behaviour_id"],
        "run_type": row["run_type"],
        "model_id": row["model_id"],
        "status": row["status"],
        "evidence_level": row["evidence_level"],
        "config": json.loads(row["config_json"]),
        "metrics": json.loads(row["metrics_json"]),
        "artifact_path": row["artifact_path"],
        "data_hash": row["data_hash"],
        "created_at": row["created_at"],
        "completed_at": row["completed_at"],
        "error": row["error"],
    }


def save_circuit(row: dict[str, Any]) -> None:
    with connect_db() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO circuits
            (id, behaviour_id, name, components_json, edges_json, evidence_level, verification_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["id"],
                row["behaviour_id"],
                row["name"],
                json.dumps(row["components"]),
                json.dumps(row["edges"]),
                row["evidence_level"],
                json.dumps(row["verification"]) if row.get("verification") is not None else None,
                row["created_at"],
            ),
        )


def get_circuit(circuit_id: str) -> dict[str, Any] | None:
    with connect_db() as conn:
        row = conn.execute("SELECT * FROM circuits WHERE id = ?", (circuit_id,)).fetchone()
    return _row_to_circuit(row) if row is not None else None


def list_circuits_for_behaviour(behaviour_id: str) -> list[dict[str, Any]]:
    with connect_db() as conn:
        rows = conn.execute(
            "SELECT * FROM circuits WHERE behaviour_id = ? ORDER BY created_at DESC",
            (behaviour_id,),
        ).fetchall()
    return [_row_to_circuit(r) for r in rows]


def _row_to_circuit(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "behaviour_id": row["behaviour_id"],
        "name": row["name"],
        "components": json.loads(row["components_json"]),
        "edges": json.loads(row["edges_json"]),
        "evidence_level": row["evidence_level"],
        "verification": json.loads(row["verification_json"]) if row["verification_json"] else None,
        "created_at": row["created_at"],
    }


def save_claim(row: dict[str, Any]) -> None:
    with connect_db() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO claims
            (id, subject_id, subject_kind, evidence_level, supporting_run_ids_json, summary, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["id"],
                row["subject_id"],
                row["subject_kind"],
                row["evidence_level"],
                json.dumps(row["supporting_run_ids"]),
                row["summary"],
                row["created_at"],
            ),
        )
