"""Persistent storage for human gameplay demonstrations.

Uses SQLite with WAL mode so demonstrations accumulate across recording
sessions.  Write operations are dispatched to a background thread via a
``queue.Queue`` producer-consumer pattern, keeping the capture loop
non-blocking.

See AUDIT_REMEDIATION_GUIDE.md § "Synchronous Database I/O in Imitation
Learning".
"""

from __future__ import annotations

import json
import logging
import os
import queue
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)

_SENTINEL = object()


@dataclass
class DemoTransition:
    """A single state-action pair from human gameplay."""

    timestamp: str
    game_phase: str
    observation: dict
    action_taken: int
    action_description: str
    action_mask: list[int]
    game_context: dict
    run_id: str
    run_outcome: Optional[str] = None


@dataclass
class DemoRun:
    """A complete recorded run."""

    run_id: str
    deck_type: str
    start_time: str
    end_time: Optional[str] = None
    outcome: Optional[str] = None
    final_ante: int = 0
    final_score: int = 0
    transitions: list[DemoTransition] = field(default_factory=list)


class DemoDatabase:
    """SQLite-backed storage for human gameplay demonstrations.

    Write operations (``start_run``, ``end_run``, ``record_transition``)
    are enqueued to a background thread so the caller is never blocked by
    disk I/O.  Read operations execute synchronously on the calling
    thread.

    Parameters
    ----------
    db_path:
        Path to the SQLite database file.
    async_writes:
        When *True* (default), writes are dispatched to a background
        thread.  Set to *False* for deterministic testing or when
        writes must be visible immediately.
    """

    def __init__(
        self,
        db_path: str = "data/demonstrations.db",
        *,
        async_writes: bool = True,
    ) -> None:
        self.db_path = db_path
        self._async = async_writes

        db_dir = os.path.dirname(db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)

        self._init_db()

        self._queue: queue.Queue[Any] = queue.Queue()
        self._writer_thread: threading.Thread | None = None
        if self._async:
            self._start_writer()

    def __enter__(self) -> DemoDatabase:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Schema initialisation
    # ------------------------------------------------------------------

    def _init_db(self) -> None:
        """Create tables if they don't exist and enable WAL mode."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    deck_type TEXT,
                    start_time TEXT,
                    end_time TEXT,
                    outcome TEXT,
                    final_ante INTEGER DEFAULT 0,
                    final_score INTEGER DEFAULT 0
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS transitions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT,
                    timestamp TEXT,
                    game_phase TEXT,
                    observation BLOB,
                    action_taken INTEGER,
                    action_description TEXT,
                    action_mask BLOB,
                    game_context TEXT,
                    FOREIGN KEY (run_id) REFERENCES runs(run_id)
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_transitions_run
                ON transitions(run_id)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_transitions_phase
                ON transitions(game_phase)
            """)

    # ------------------------------------------------------------------
    # Background writer (producer-consumer)
    # ------------------------------------------------------------------

    def _start_writer(self) -> None:
        """Launch the background writer thread."""
        self._writer_thread = threading.Thread(
            target=self._writer_loop, daemon=True, name="demo-db-writer",
        )
        self._writer_thread.start()

    def _writer_loop(self) -> None:
        """Consume write tasks from the queue until sentinel received."""
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL")
        try:
            while True:
                item = self._queue.get()
                if item is _SENTINEL:
                    self._queue.task_done()
                    break
                sql, params = item
                try:
                    conn.execute(sql, params)
                    conn.commit()
                except Exception:
                    logger.exception("Background DB write failed")
                self._queue.task_done()
        finally:
            conn.close()

    def _enqueue(self, sql: str, params: tuple) -> None:
        """Enqueue a write or execute synchronously if async is off."""
        if self._async:
            self._queue.put((sql, params))
        else:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(sql, params)

    # ------------------------------------------------------------------
    # Write API (non-blocking when async_writes=True)
    # ------------------------------------------------------------------

    def start_run(self, run_id: str, deck_type: str) -> None:
        """Record the start of a new demonstration run."""
        self._enqueue(
            "INSERT INTO runs (run_id, deck_type, start_time) VALUES (?, ?, ?)",
            (run_id, deck_type, datetime.now().isoformat()),
        )

    def end_run(
        self,
        run_id: str,
        outcome: str,
        final_ante: int,
        final_score: int,
    ) -> None:
        """Record the end of a demonstration run."""
        self._enqueue(
            "UPDATE runs SET end_time=?, outcome=?, final_ante=?, "
            "final_score=? WHERE run_id=?",
            (
                datetime.now().isoformat(),
                outcome,
                final_ante,
                final_score,
                run_id,
            ),
        )

    def record_transition(self, transition: DemoTransition) -> None:
        """Enqueue a single state-action pair for background persistence."""
        obs_bytes = self._serialize_observation(transition.observation)
        mask_bytes = np.array(
            transition.action_mask, dtype=np.int8,
        ).tobytes()

        self._enqueue(
            "INSERT INTO transitions "
            "(run_id, timestamp, game_phase, observation, action_taken, "
            "action_description, action_mask, game_context) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                transition.run_id,
                transition.timestamp,
                transition.game_phase,
                obs_bytes,
                transition.action_taken,
                transition.action_description,
                mask_bytes,
                json.dumps(transition.game_context),
            ),
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def flush(self, timeout: float | None = None) -> None:
        """Block until all enqueued writes have been persisted."""
        if self._async:
            self._queue.join()

    def close(self) -> None:
        """Drain the queue and shut down the background writer."""
        if self._async and self._writer_thread is not None:
            self._queue.put(_SENTINEL)
            self._writer_thread.join(timeout=5.0)
            self._writer_thread = None

    @property
    def pending_writes(self) -> int:
        """Number of write operations waiting in the queue."""
        return self._queue.qsize()

    # ------------------------------------------------------------------
    # Read API (synchronous — always on calling thread)
    # ------------------------------------------------------------------

    def get_all_transitions(
        self,
        phase_filter: Optional[str] = None,
        outcome_filter: Optional[str] = None,
    ) -> list[DemoTransition]:
        """Retrieve transitions, optionally filtered by phase and/or outcome."""
        self.flush()
        query = (
            "SELECT t.run_id, t.timestamp, t.game_phase, t.observation, "
            "t.action_taken, t.action_description, t.action_mask, "
            "t.game_context "
            "FROM transitions t "
            "JOIN runs r ON t.run_id = r.run_id "
            "WHERE 1=1"
        )
        params: list[str] = []
        if phase_filter:
            query += " AND t.game_phase = ?"
            params.append(phase_filter)
        if outcome_filter:
            query += " AND r.outcome = ?"
            params.append(outcome_filter)

        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(query, params).fetchall()

        return [self._row_to_transition(row) for row in rows]

    def get_training_data(
        self,
        phase_filter: Optional[str] = None,
        wins_only: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (observations, actions, masks) as numpy arrays."""
        outcome_filter = "win" if wins_only else None
        transitions = self.get_all_transitions(phase_filter, outcome_filter)

        if not transitions:
            raise ValueError("No transitions found matching filters")

        observations = []
        actions = []
        masks = []

        for t in transitions:
            obs_flat = self._flatten_observation(t.observation)
            observations.append(obs_flat)
            actions.append(t.action_taken)
            masks.append(t.action_mask)

        return (
            np.array(observations, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(masks, dtype=np.int8),
        )

    def get_stats(self) -> dict:
        """Return summary statistics about the database."""
        self.flush()
        with sqlite3.connect(self.db_path) as conn:
            total_runs = conn.execute(
                "SELECT COUNT(*) FROM runs",
            ).fetchone()[0]
            total_transitions = conn.execute(
                "SELECT COUNT(*) FROM transitions",
            ).fetchone()[0]
            wins = conn.execute(
                "SELECT COUNT(*) FROM runs WHERE outcome='win'",
            ).fetchone()[0]
            losses = conn.execute(
                "SELECT COUNT(*) FROM runs WHERE outcome='loss'",
            ).fetchone()[0]

            phase_counts = dict(
                conn.execute(
                    "SELECT game_phase, COUNT(*) "
                    "FROM transitions GROUP BY game_phase",
                ).fetchall()
            )

        return {
            "total_runs": total_runs,
            "total_transitions": total_transitions,
            "wins": wins,
            "losses": losses,
            "win_rate": wins / max(total_runs, 1),
            "transitions_per_phase": phase_counts,
        }

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _serialize_observation(obs: dict) -> bytes:
        """Serialize observation dict to bytes."""
        serializable: dict = {}
        for key, value in obs.items():
            if isinstance(value, np.ndarray):
                serializable[key] = {
                    "data": value.tolist(),
                    "dtype": str(value.dtype),
                }
            else:
                serializable[key] = value
        return json.dumps(serializable).encode()

    @staticmethod
    def _deserialize_observation(obs_bytes: bytes) -> dict:
        """Deserialize observation dict from bytes."""
        data = json.loads(obs_bytes.decode())
        result: dict = {}
        for key, value in data.items():
            if isinstance(value, dict) and "data" in value and "dtype" in value:
                result[key] = np.array(value["data"], dtype=value["dtype"])
            else:
                result[key] = value
        return result

    @staticmethod
    def _flatten_observation(obs: dict) -> np.ndarray:
        """Flatten observation dict into a single vector.

        Uses sorted keys to match ``FlattenObservation`` wrapper ordering.
        """
        arrays: list[np.ndarray] = []
        for key in sorted(obs.keys()):
            val = obs[key]
            if isinstance(val, np.ndarray):
                arrays.append(val.astype(np.float32).flatten())
            elif isinstance(val, (int, float)):
                arrays.append(np.array([val], dtype=np.float32))
        return np.concatenate(arrays) if arrays else np.zeros(0, dtype=np.float32)

    def _row_to_transition(self, row: tuple) -> DemoTransition:
        """Convert a database row to a DemoTransition."""
        return DemoTransition(
            run_id=row[0],
            timestamp=row[1],
            game_phase=row[2],
            observation=self._deserialize_observation(row[3]),
            action_taken=row[4],
            action_description=row[5],
            action_mask=list(np.frombuffer(row[6], dtype=np.int8)),
            game_context=json.loads(row[7]),
        )
