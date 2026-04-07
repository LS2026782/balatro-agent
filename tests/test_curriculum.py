"""Tests for curriculum learning and pretrained weight loading (Phase 3)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from balatro.agent.networks import BalatroActorCritic
from balatro.engine.models import DeckType
from balatro.env.balatro_env import BalatroEnv
from balatro.env.curriculum import CurriculumWrapper
from balatro.env.wrappers import FlattenObservation


# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------


def _make_env(seed: int = 42) -> BalatroEnv:
    return BalatroEnv(deck_type=DeckType.RED, seed=seed)


def _reset_and_get_target(
    wrapper: CurriculumWrapper,
) -> int:
    """Reset the wrapper and return the inner blind target."""
    wrapper.reset(seed=42)
    inner: BalatroEnv = wrapper.env  # type: ignore[assignment]
    assert inner.game is not None
    return inner.game.state_manager.state.blind_target


# -------------------------------------------------------------------
# Part A — CurriculumWrapper
# -------------------------------------------------------------------


class TestDifficultyScaling:
    """Blind target scaling at different difficulty levels."""

    def test_difficulty_01_reduces_target(self) -> None:
        base_env = _make_env()
        base_env.reset(seed=42)
        assert base_env.game is not None
        original = base_env.game.state_manager.state.blind_target

        wrapper = CurriculumWrapper(_make_env(), difficulty=0.1)
        scaled = _reset_and_get_target(wrapper)

        expected = max(int(original * 0.1), 10)
        assert scaled == expected

    def test_difficulty_10_leaves_target_unchanged(self) -> None:
        base_env = _make_env()
        base_env.reset(seed=42)
        assert base_env.game is not None
        original = base_env.game.state_manager.state.blind_target

        wrapper = CurriculumWrapper(_make_env(), difficulty=1.0)
        scaled = _reset_and_get_target(wrapper)

        assert scaled == max(original, 10)


class TestSetDifficulty:
    """set_difficulty() updates the factor."""

    def test_updates_factor(self) -> None:
        wrapper = CurriculumWrapper(_make_env(), difficulty=0.5)
        wrapper.set_difficulty(0.3)
        assert wrapper.difficulty == pytest.approx(0.3)

    def test_clamps_above_one(self) -> None:
        wrapper = CurriculumWrapper(_make_env(), difficulty=0.5)
        wrapper.set_difficulty(1.5)
        assert wrapper.difficulty == pytest.approx(1.0)

    def test_clamps_below_zero(self) -> None:
        wrapper = CurriculumWrapper(_make_env(), difficulty=0.5)
        wrapper.set_difficulty(-0.2)
        assert wrapper.difficulty == pytest.approx(0.0)


class TestMinimumBlindTarget:
    """Blind target never drops below the floor of 10."""

    def test_min_target_is_ten(self) -> None:
        wrapper = CurriculumWrapper(_make_env(), difficulty=0.001)
        target = _reset_and_get_target(wrapper)
        assert target >= 10


class TestAutoCurriculum:
    """auto_curriculum() adjusts difficulty based on win rate."""

    def test_increases_on_high_win_rate(self) -> None:
        wrapper = CurriculumWrapper(_make_env(), difficulty=0.3)
        wins: list[bool] = [True] * 90 + [False] * 10
        new_diff = wrapper.auto_curriculum(
            wins, threshold=0.8, increment=0.1,
        )
        assert new_diff == pytest.approx(0.4)

    def test_no_increase_below_threshold(self) -> None:
        wrapper = CurriculumWrapper(_make_env(), difficulty=0.3)
        wins: list[bool] = [True] * 70 + [False] * 30
        new_diff = wrapper.auto_curriculum(
            wins, threshold=0.8, increment=0.1,
        )
        assert new_diff == pytest.approx(0.3)

    def test_capped_at_one(self) -> None:
        wrapper = CurriculumWrapper(_make_env(), difficulty=0.95)
        wins: list[bool] = [True] * 100
        new_diff = wrapper.auto_curriculum(
            wins, threshold=0.8, increment=0.1,
        )
        assert new_diff == pytest.approx(1.0)

    def test_empty_history_no_change(self) -> None:
        wrapper = CurriculumWrapper(_make_env(), difficulty=0.5)
        new_diff = wrapper.auto_curriculum(
            [], threshold=0.8, increment=0.1,
        )
        assert new_diff == pytest.approx(0.5)

    def test_uses_last_100(self) -> None:
        wrapper = CurriculumWrapper(_make_env(), difficulty=0.3)
        old_losses: list[bool] = [False] * 200
        recent_wins: list[bool] = [True] * 100
        history = old_losses + recent_wins
        new_diff = wrapper.auto_curriculum(
            history, threshold=0.8, increment=0.1,
        )
        assert new_diff == pytest.approx(0.4)


class TestWrapperStack:
    """CurriculumWrapper integrates correctly with FlattenObservation."""

    def test_flatten_produces_valid_obs(self) -> None:
        env = _make_env()
        cur = CurriculumWrapper(env, difficulty=0.5)
        flat = FlattenObservation(cur)

        obs, info = flat.reset(seed=42)
        assert obs.shape == flat.observation_space.shape
        assert "action_mask" in info

    def test_step_through_wrapper_stack(self) -> None:
        env = _make_env()
        cur = CurriculumWrapper(env, difficulty=0.5)
        flat = FlattenObservation(cur)

        obs, info = flat.reset(seed=42)
        mask = info["action_mask"]
        action = int(np.argmax(mask))
        obs2, reward, term, trunc, info2 = flat.step(action)
        assert obs2.shape == flat.observation_space.shape


class TestStepScaling:
    """Blind target is scaled after step() as well as reset()."""

    def test_target_scaled_after_step(self) -> None:
        wrapper = CurriculumWrapper(_make_env(), difficulty=0.1)
        wrapper.reset(seed=42)

        inner: BalatroEnv = wrapper.env  # type: ignore[assignment]
        assert inner.game is not None

        mask = np.ones(496, dtype=np.float32)
        from balatro.env.action_space import compute_action_mask

        mask = compute_action_mask(
            inner.game.state_manager.state,
        ).astype(np.float32)
        action = int(np.argmax(mask))
        wrapper.step(action)

        target = inner.game.state_manager.state.blind_target
        assert target >= 10


# -------------------------------------------------------------------
# Part B — Pretrained weight loading
# -------------------------------------------------------------------


class TestPretrainedWeightLoading:
    """Loading BC-pretrained weights via strict=False."""

    def _save_bc_checkpoint(self, path: Path) -> None:
        """Create a small BC checkpoint with only tactical heads."""
        net = BalatroActorCritic(
            obs_dim=64, action_dim=496,
            hidden_dim=32, n_layers=2,
        )
        for p in net.parameters():
            p.data.fill_(0.42)
        torch.save(net.state_dict(), str(path))

    def test_loads_without_error(self, tmp_path: Path) -> None:
        ckpt = tmp_path / "bc.pt"
        self._save_bc_checkpoint(ckpt)

        net = BalatroActorCritic(
            obs_dim=64, action_dim=496,
            hidden_dim=32, n_layers=2,
        )
        state_dict = torch.load(str(ckpt), weights_only=True)
        net.load_state_dict(state_dict, strict=False)

    def test_loaded_differs_from_fresh(self, tmp_path: Path) -> None:
        ckpt = tmp_path / "bc.pt"
        self._save_bc_checkpoint(ckpt)

        fresh = BalatroActorCritic(
            obs_dim=64, action_dim=496,
            hidden_dim=32, n_layers=2,
        )
        loaded = BalatroActorCritic(
            obs_dim=64, action_dim=496,
            hidden_dim=32, n_layers=2,
        )
        sd = torch.load(str(ckpt), weights_only=True)
        loaded.load_state_dict(sd, strict=False)

        obs = torch.randn(2, 64)
        with torch.no_grad():
            cl_fresh, ml_fresh, _ = fresh.forward_factored_tactical(obs)
            cl_loaded, ml_loaded, _ = loaded.forward_factored_tactical(obs)

        assert not torch.allclose(cl_fresh, cl_loaded)


# -------------------------------------------------------------------
# Part C — CLI flags
# -------------------------------------------------------------------


class TestCLIFlags:
    """train.py accepts the new CLI flags."""

    def test_pretrained_flag(self) -> None:
        result = subprocess.run(
            [sys.executable, "scripts/train.py", "--help"],
            capture_output=True, text=True,
            cwd=str(Path(__file__).resolve().parent.parent),
        )
        assert "--pretrained" in result.stdout

    def test_curriculum_flag(self) -> None:
        result = subprocess.run(
            [sys.executable, "scripts/train.py", "--help"],
            capture_output=True, text=True,
            cwd=str(Path(__file__).resolve().parent.parent),
        )
        assert "--curriculum" in result.stdout

    def test_initial_difficulty_flag(self) -> None:
        result = subprocess.run(
            [sys.executable, "scripts/train.py", "--help"],
            capture_output=True, text=True,
            cwd=str(Path(__file__).resolve().parent.parent),
        )
        assert "--initial-difficulty" in result.stdout

    def test_difficulty_increment_flag(self) -> None:
        result = subprocess.run(
            [sys.executable, "scripts/train.py", "--help"],
            capture_output=True, text=True,
            cwd=str(Path(__file__).resolve().parent.parent),
        )
        assert "--difficulty-increment" in result.stdout

    def test_difficulty_threshold_flag(self) -> None:
        result = subprocess.run(
            [sys.executable, "scripts/train.py", "--help"],
            capture_output=True, text=True,
            cwd=str(Path(__file__).resolve().parent.parent),
        )
        assert "--difficulty-threshold" in result.stdout
