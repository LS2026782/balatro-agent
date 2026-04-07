"""Tests for the imitation learning pipeline.

Covers:
- ``DemoDatabase`` — persistence, retrieval, filtering, stats
- ``ActionDetector`` — hand play, discard, buy, sell, phase transitions
- ``BCTrainer`` and ``DemoDataset`` — dataset shapes, training step
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from balatro.agent.networks import BalatroActorCritic
from balatro.imitation.action_detector import ActionDetector, DetectedAction
from balatro.imitation.bc_trainer import BCTrainer, DemoDataset
from balatro.imitation.demo_database import DemoDatabase, DemoTransition

# -----------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------

OBS_DIM = 64
ACTION_DIM = 496


def _make_observation(
    *,
    hand_card_count: int = 0,
    joker_count: int = 0,
    total_detections: int = 0,
    phase: str | None = None,
    money: int | None = None,
    score: int | None = None,
) -> dict:
    """Create a minimal observation dict with detection metadata."""
    return {
        "hand": np.zeros(8 * 36, dtype=np.float32),
        "jokers": np.zeros(5 * 160, dtype=np.float32),
        "status": np.zeros(15, dtype=np.float32),
        "_hand_card_count": hand_card_count,
        "_joker_count": joker_count,
        "_total_detections": total_detections,
        "_detection_counts": {},
        "_phase": phase,
        "_raw_ocr": {"money": money, "score": score},
    }


def _make_status(
    *,
    money: float = 0.0,
    score: float = 0.0,
    phase_hand: float = 0.0,
    phase_shop: float = 0.0,
    phase_select: float = 0.0,
) -> np.ndarray:
    """Build a 15-element status vector with specified values."""
    status = np.zeros(15, dtype=np.float32)
    status[0] = money / 200.0
    if score > 0:
        status[6] = np.log10(max(score, 1.0)) / 10.0
    status[12] = phase_hand
    status[13] = phase_shop
    status[14] = phase_select
    return status


@pytest.fixture()
def db_path(tmp_path: Path) -> str:
    """Return a temporary database path."""
    return str(tmp_path / "test_demos.db")


@pytest.fixture()
def db(db_path: str) -> DemoDatabase:
    """Create a fresh DemoDatabase with sync writes for deterministic tests."""
    return DemoDatabase(db_path, async_writes=False)


@pytest.fixture()
def small_network() -> BalatroActorCritic:
    """Tiny network for fast BC tests."""
    return BalatroActorCritic(
        obs_dim=OBS_DIM, action_dim=ACTION_DIM, hidden_dim=32, n_layers=2,
    )


# -----------------------------------------------------------------------
# DemoDatabase Tests
# -----------------------------------------------------------------------


class TestDemoDatabase:
    """Tests for the demonstration database."""

    def test_tables_created(self, db: DemoDatabase) -> None:
        """Tables exist after initialization."""
        import sqlite3
        with sqlite3.connect(db.db_path) as conn:
            tables = [
                row[0] for row in
                conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'",
                ).fetchall()
            ]
        assert "runs" in tables
        assert "transitions" in tables

    def test_start_and_end_run(self, db: DemoDatabase) -> None:
        """Can start and end a run."""
        db.start_run("run-001", "red")
        db.end_run("run-001", "win", final_ante=8, final_score=100_000)

        import sqlite3
        with sqlite3.connect(db.db_path) as conn:
            row = conn.execute(
                "SELECT outcome, final_ante FROM runs WHERE run_id=?",
                ("run-001",),
            ).fetchone()
        assert row is not None
        assert row[0] == "win"
        assert row[1] == 8

    def test_record_and_retrieve_transition(
        self, db: DemoDatabase,
    ) -> None:
        """Record a transition and read it back."""
        db.start_run("run-002", "blue")

        obs = _make_observation()
        obs["hand"][:36] = 1.0

        transition = DemoTransition(
            timestamp="2026-01-01T00:00:00",
            game_phase="hand",
            observation=obs,
            action_taken=42,
            action_description="play_hand: pair",
            action_mask=[1] * 496,
            game_context={"money": 10},
            run_id="run-002",
        )
        db.record_transition(transition)

        results = db.get_all_transitions()
        assert len(results) == 1
        t = results[0]
        assert t.action_taken == 42
        assert t.game_phase == "hand"
        assert t.run_id == "run-002"
        np.testing.assert_array_equal(t.observation["hand"][:36], 1.0)

    def test_get_training_data_shapes(self, db: DemoDatabase) -> None:
        """Training data arrays have correct shapes."""
        db.start_run("run-003", "red")
        for i in range(5):
            db.record_transition(DemoTransition(
                timestamp=f"2026-01-01T00:00:{i:02d}",
                game_phase="hand",
                observation=_make_observation(),
                action_taken=i,
                action_description=f"action {i}",
                action_mask=[1] * 496,
                game_context={},
                run_id="run-003",
            ))

        obs, actions, masks = db.get_training_data()
        assert obs.shape[0] == 5
        assert actions.shape == (5,)
        assert masks.shape == (5, 496)
        assert obs.dtype == np.float32
        assert actions.dtype == np.int64

    def test_filter_by_phase(self, db: DemoDatabase) -> None:
        """Phase filtering returns only matching transitions."""
        db.start_run("run-004", "red")
        db.record_transition(DemoTransition(
            timestamp="2026-01-01",
            game_phase="hand",
            observation=_make_observation(),
            action_taken=0,
            action_description="play",
            action_mask=[1] * 496,
            game_context={},
            run_id="run-004",
        ))
        db.record_transition(DemoTransition(
            timestamp="2026-01-01",
            game_phase="shop",
            observation=_make_observation(),
            action_taken=1,
            action_description="buy",
            action_mask=[1] * 496,
            game_context={},
            run_id="run-004",
        ))

        hand_results = db.get_all_transitions(phase_filter="hand")
        assert len(hand_results) == 1
        assert hand_results[0].game_phase == "hand"

    def test_filter_by_outcome(self, db: DemoDatabase) -> None:
        """Outcome filtering returns only matching run's transitions."""
        db.start_run("run-win", "red")
        db.end_run("run-win", "win", 8, 100_000)
        db.record_transition(DemoTransition(
            timestamp="2026-01-01",
            game_phase="hand",
            observation=_make_observation(),
            action_taken=0,
            action_description="play",
            action_mask=[1] * 496,
            game_context={},
            run_id="run-win",
        ))

        db.start_run("run-loss", "red")
        db.end_run("run-loss", "loss", 3, 10_000)
        db.record_transition(DemoTransition(
            timestamp="2026-01-01",
            game_phase="hand",
            observation=_make_observation(),
            action_taken=1,
            action_description="discard",
            action_mask=[1] * 496,
            game_context={},
            run_id="run-loss",
        ))

        wins = db.get_all_transitions(outcome_filter="win")
        assert len(wins) == 1
        assert wins[0].run_id == "run-win"

    def test_stats_correct(self, db: DemoDatabase) -> None:
        """Stats reflect database contents."""
        db.start_run("r1", "red")
        db.end_run("r1", "win", 8, 100_000)
        db.start_run("r2", "blue")
        db.end_run("r2", "loss", 3, 5_000)

        db.record_transition(DemoTransition(
            timestamp="2026-01-01",
            game_phase="hand",
            observation=_make_observation(),
            action_taken=0,
            action_description="x",
            action_mask=[1] * 496,
            game_context={},
            run_id="r1",
        ))
        db.record_transition(DemoTransition(
            timestamp="2026-01-01",
            game_phase="shop",
            observation=_make_observation(),
            action_taken=1,
            action_description="y",
            action_mask=[1] * 496,
            game_context={},
            run_id="r2",
        ))

        stats = db.get_stats()
        assert stats["total_runs"] == 2
        assert stats["total_transitions"] == 2
        assert stats["wins"] == 1
        assert stats["losses"] == 1
        assert stats["win_rate"] == 0.5
        assert stats["transitions_per_phase"]["hand"] == 1
        assert stats["transitions_per_phase"]["shop"] == 1

    def test_empty_database_stats(self, db_path: str) -> None:
        """Empty database returns zero stats."""
        db = DemoDatabase(db_path)
        stats = db.get_stats()
        assert stats["total_runs"] == 0
        assert stats["total_transitions"] == 0
        assert stats["wins"] == 0
        assert stats["win_rate"] == 0.0


# -----------------------------------------------------------------------
# ActionDetector Tests
# -----------------------------------------------------------------------


class TestActionDetector:
    """Tests for the action detector."""

    def test_detect_play_hand_from_counts(self) -> None:
        """Detects play_hand when hand card count drops by 3+."""
        detector = ActionDetector()

        prev = _make_observation(
            hand_card_count=8, total_detections=15, phase="hand",
        )
        curr = _make_observation(
            hand_card_count=3, total_detections=10, phase="hand",
        )

        action = detector.detect_action(curr, prev)
        assert action is not None
        assert action.action_type == "play_hand"
        assert action.confidence >= 0.7

    def test_detect_play_hand_from_score(self) -> None:
        """Detects play_hand when OCR score increases."""
        detector = ActionDetector()

        prev = _make_observation(
            hand_card_count=8, total_detections=15,
            phase="hand", score=100,
        )
        curr = _make_observation(
            hand_card_count=3, total_detections=10,
            phase="hand", score=500,
        )

        action = detector.detect_action(curr, prev)
        assert action is not None
        assert action.action_type == "play_hand"
        assert action.confidence >= 0.8

    def test_detect_discard(self) -> None:
        """Detects discard when hand count drops by 1-2."""
        detector = ActionDetector()

        prev = _make_observation(
            hand_card_count=8, total_detections=15,
            phase="hand", score=100,
        )
        curr = _make_observation(
            hand_card_count=6, total_detections=13,
            phase="hand", score=100,
        )

        action = detector.detect_action(curr, prev)
        assert action is not None
        assert action.action_type == "discard"
        assert action.confidence >= 0.65

    def test_detect_buy_joker(self) -> None:
        """Detects buy when joker count increases."""
        detector = ActionDetector()

        prev = _make_observation(
            joker_count=1, total_detections=10, phase="shop",
        )
        curr = _make_observation(
            joker_count=2, total_detections=11, phase="shop",
        )

        action = detector.detect_action(curr, prev)
        assert action is not None
        assert action.action_type == "buy"
        assert action.action_details["item_type"] == "joker"

    def test_detect_sell_joker(self) -> None:
        """Detects sell when joker count drops and money increases."""
        detector = ActionDetector()

        prev = _make_observation(
            joker_count=2, total_detections=10,
            phase="shop", money=30,
        )
        curr = _make_observation(
            joker_count=1, total_detections=9,
            phase="shop", money=35,
        )

        action = detector.detect_action(curr, prev)
        assert action is not None
        assert action.action_type == "sell"

    def test_detect_phase_transition_play_blind(self) -> None:
        """Detects play_blind on blind_select -> hand transition."""
        detector = ActionDetector()

        prev = _make_observation(
            total_detections=5, phase="blind_select",
        )
        curr = _make_observation(
            hand_card_count=8, total_detections=15, phase="hand",
        )

        action = detector.detect_action(curr, prev)
        assert action is not None
        assert action.action_type == "play_blind"
        assert action.confidence >= 0.9

    def test_detect_from_counts_fallback(self) -> None:
        """Detection-count heuristic fires when phase is unknown."""
        detector = ActionDetector()

        prev = _make_observation(
            hand_card_count=8, joker_count=2, total_detections=15,
        )
        curr = _make_observation(
            hand_card_count=3, joker_count=2, total_detections=10,
        )

        action = detector.detect_action(curr, prev)
        assert action is not None
        assert action.action_type == "play_hand"

    def test_no_action_when_nothing_changes(self) -> None:
        """Returns None when two identical states."""
        detector = ActionDetector()

        state = _make_observation(
            hand_card_count=8, joker_count=2, total_detections=15,
            phase="hand", score=100,
        )

        action = detector.detect_action(state, state.copy())
        assert action is None


# -----------------------------------------------------------------------
# BCTrainer / DemoDataset Tests
# -----------------------------------------------------------------------


class TestDemoDataset:
    """Tests for the PyTorch demo dataset."""

    def test_shapes_and_types(self) -> None:
        """Dataset items have correct shapes and types."""
        obs = np.random.randn(10, OBS_DIM).astype(np.float32)
        actions = np.arange(10, dtype=np.int64)
        masks = np.ones((10, ACTION_DIM), dtype=np.int8)

        ds = DemoDataset(obs, actions, masks)
        assert len(ds) == 10

        o, a, m = ds[0]
        assert o.shape == (OBS_DIM,)
        assert o.dtype == torch.float32
        assert a.dtype == torch.long
        assert m.shape == (ACTION_DIM,)


class TestBCTrainer:
    """Tests for behavioral cloning training."""

    def _populate_db(self, db: DemoDatabase, n: int = 20) -> None:
        """Add dummy transitions to the database."""
        db.start_run("train-run", "red")
        db.end_run("train-run", "win", 8, 100_000)
        for i in range(n):
            obs = {"features": np.random.randn(OBS_DIM).astype(np.float32)}
            db.record_transition(DemoTransition(
                timestamp=f"2026-01-01T00:00:{i:02d}",
                game_phase="hand",
                observation=obs,
                action_taken=i % ACTION_DIM,
                action_description=f"action_{i}",
                action_mask=[1] * ACTION_DIM,
                game_context={},
                run_id="train-run",
            ))

    def test_one_training_step(
        self, small_network: BalatroActorCritic, tmp_path: Path,
    ) -> None:
        """Single epoch of BC training completes without error."""
        db = DemoDatabase(str(tmp_path / "bc_test.db"))
        self._populate_db(db)

        trainer = BCTrainer(
            network=small_network, db=db,
            lr=1e-3, batch_size=8, val_split=0.2,
        )
        history = trainer.train(epochs=1)
        assert "train_loss" in history
        assert len(history["train_loss"]) == 1

    def test_predictions_change_after_training(
        self, small_network: BalatroActorCritic, tmp_path: Path,
    ) -> None:
        """Network predictions change after several BC epochs."""
        db = DemoDatabase(str(tmp_path / "bc_test2.db"))
        self._populate_db(db, n=50)

        test_obs = torch.randn(1, OBS_DIM)
        with torch.no_grad():
            logits_before, _ = small_network(test_obs)

        trainer = BCTrainer(
            network=small_network, db=db,
            lr=1e-2, batch_size=16, val_split=0.1,
        )
        trainer.train(epochs=5)

        with torch.no_grad():
            logits_after, _ = small_network(test_obs)

        assert not torch.allclose(logits_before, logits_after)

    def test_checkpoint_save_and_load(
        self, tmp_path: Path,
    ) -> None:
        """Checkpoint round-trips correctly."""
        db = DemoDatabase(str(tmp_path / "bc_ckpt.db"))
        self._populate_db(db)

        net1 = BalatroActorCritic(
            obs_dim=OBS_DIM, action_dim=ACTION_DIM,
            hidden_dim=32, n_layers=2,
        )
        ckpt_path = str(tmp_path / "test_bc.pt")
        trainer = BCTrainer(
            network=net1, db=db,
            lr=1e-3, batch_size=8, val_split=0.2,
        )
        trainer.train(epochs=2, checkpoint_path=ckpt_path)
        assert os.path.exists(ckpt_path)

        checkpoint = torch.load(ckpt_path, map_location="cpu")
        assert checkpoint["training_type"] == "behavioral_cloning"
        assert "model_state_dict" in checkpoint

        net2 = BalatroActorCritic(
            obs_dim=OBS_DIM, action_dim=ACTION_DIM,
            hidden_dim=32, n_layers=2,
        )
        net2.load_state_dict(checkpoint["model_state_dict"])

        net1.eval()
        net2.eval()
        test_obs = torch.randn(1, OBS_DIM)
        with torch.no_grad():
            out1, _ = net1(test_obs)
            out2, _ = net2(test_obs)
        torch.testing.assert_close(out1, out2)


# -----------------------------------------------------------------------
# Async producer-consumer and WAL mode tests
# -----------------------------------------------------------------------

import sqlite3
import threading
import time


class TestAsyncDatabaseWrites:
    """Verify the background writer thread and WAL mode."""

    def test_wal_mode_enabled(self, db_path: str) -> None:
        db = DemoDatabase(db_path, async_writes=False)
        with sqlite3.connect(db.db_path) as conn:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert mode == "wal"

    def test_async_writes_visible_after_flush(self, db_path: str) -> None:
        db = DemoDatabase(db_path, async_writes=True)
        db.start_run("async-run", "red")
        db.record_transition(DemoTransition(
            timestamp="2026-01-01T00:00:00",
            game_phase="hand",
            observation=_make_observation(),
            action_taken=1,
            action_description="play_hand",
            action_mask=[1] * 496,
            game_context={},
            run_id="async-run",
        ))
        db.flush()

        with sqlite3.connect(db.db_path) as conn:
            count = conn.execute(
                "SELECT COUNT(*) FROM transitions WHERE run_id='async-run'",
            ).fetchone()[0]
        assert count == 1
        db.close()

    def test_multiple_transitions_ordered(self, db_path: str) -> None:
        db = DemoDatabase(db_path, async_writes=True)
        db.start_run("order-run", "blue")
        for i in range(20):
            db.record_transition(DemoTransition(
                timestamp=f"2026-01-01T00:00:{i:02d}",
                game_phase="hand",
                observation=_make_observation(),
                action_taken=i,
                action_description=f"action-{i}",
                action_mask=[1] * 496,
                game_context={"step": i},
                run_id="order-run",
            ))
        db.flush()

        with sqlite3.connect(db.db_path) as conn:
            rows = conn.execute(
                "SELECT action_taken FROM transitions "
                "WHERE run_id='order-run' ORDER BY id",
            ).fetchall()
        assert [r[0] for r in rows] == list(range(20))
        db.close()

    def test_close_drains_queue(self, db_path: str) -> None:
        db = DemoDatabase(db_path, async_writes=True)
        db.start_run("drain-run", "red")
        for i in range(10):
            db.record_transition(DemoTransition(
                timestamp=f"2026-01-01T00:00:{i:02d}",
                game_phase="shop",
                observation=_make_observation(),
                action_taken=i,
                action_description=f"buy-{i}",
                action_mask=[1] * 496,
                game_context={},
                run_id="drain-run",
            ))
        db.close()

        with sqlite3.connect(db.db_path) as conn:
            count = conn.execute(
                "SELECT COUNT(*) FROM transitions WHERE run_id='drain-run'",
            ).fetchone()[0]
        assert count == 10

    def test_context_manager_closes(self, db_path: str) -> None:
        with DemoDatabase(db_path, async_writes=True) as db:
            db.start_run("ctx-run", "red")
            db.record_transition(DemoTransition(
                timestamp="2026-01-01T00:00:00",
                game_phase="hand",
                observation=_make_observation(),
                action_taken=0,
                action_description="play",
                action_mask=[1] * 496,
                game_context={},
                run_id="ctx-run",
            ))

        with sqlite3.connect(db_path) as conn:
            count = conn.execute(
                "SELECT COUNT(*) FROM transitions WHERE run_id='ctx-run'",
            ).fetchone()[0]
        assert count == 1

    def test_pending_writes_decreases(self, db_path: str) -> None:
        db = DemoDatabase(db_path, async_writes=True)
        db.start_run("pending-run", "red")
        for i in range(5):
            db.record_transition(DemoTransition(
                timestamp=f"2026-01-01T00:00:{i:02d}",
                game_phase="hand",
                observation=_make_observation(),
                action_taken=i,
                action_description=f"a-{i}",
                action_mask=[1] * 496,
                game_context={},
                run_id="pending-run",
            ))
        db.flush()
        assert db.pending_writes == 0
        db.close()

    def test_sync_mode_writes_immediately(self, db_path: str) -> None:
        db = DemoDatabase(db_path, async_writes=False)
        db.start_run("sync-run", "red")
        db.record_transition(DemoTransition(
            timestamp="2026-01-01T00:00:00",
            game_phase="hand",
            observation=_make_observation(),
            action_taken=99,
            action_description="sync-write",
            action_mask=[1] * 496,
            game_context={},
            run_id="sync-run",
        ))

        with sqlite3.connect(db.db_path) as conn:
            count = conn.execute(
                "SELECT COUNT(*) FROM transitions WHERE run_id='sync-run'",
            ).fetchone()[0]
        assert count == 1

    def test_writer_thread_is_daemon(self, db_path: str) -> None:
        db = DemoDatabase(db_path, async_writes=True)
        assert db._writer_thread is not None
        assert db._writer_thread.daemon is True
        assert db._writer_thread.name == "demo-db-writer"
        db.close()

    def test_get_all_transitions_auto_flushes(self, db_path: str) -> None:
        db = DemoDatabase(db_path, async_writes=True)
        db.start_run("autoflush-run", "red")
        db.record_transition(DemoTransition(
            timestamp="2026-01-01T00:00:00",
            game_phase="hand",
            observation=_make_observation(),
            action_taken=7,
            action_description="auto",
            action_mask=[1] * 496,
            game_context={},
            run_id="autoflush-run",
        ))
        results = db.get_all_transitions()
        assert len(results) == 1
        assert results[0].action_taken == 7
        db.close()

    def test_get_stats_auto_flushes(self, db_path: str) -> None:
        db = DemoDatabase(db_path, async_writes=True)
        db.start_run("stats-run", "red")
        db.record_transition(DemoTransition(
            timestamp="2026-01-01T00:00:00",
            game_phase="shop",
            observation=_make_observation(),
            action_taken=0,
            action_description="s",
            action_mask=[1] * 496,
            game_context={},
            run_id="stats-run",
        ))
        stats = db.get_stats()
        assert stats["total_transitions"] == 1
        assert stats["total_runs"] == 1
        db.close()

    def test_no_sync_insert_in_record_transition(self) -> None:
        """Verify record_transition no longer opens its own connection."""
        import inspect
        source = inspect.getsource(DemoDatabase.record_transition)
        assert "sqlite3.connect" not in source
        assert "conn.execute" not in source
