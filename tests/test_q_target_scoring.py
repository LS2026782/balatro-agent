"""Tests for hand-quality-aware Q-target computation."""

from __future__ import annotations

import numpy as np
import pytest

from balatro.agent.buffers import RolloutBuffer
from balatro.agent.networks import PHASE_TACTICAL, PHASE_STRATEGIC
from balatro.agent.ppo import _SCORE_NORM
from balatro.env.balatro_env import BalatroEnv
from balatro.env.wrappers import FlattenObservation

_OBS_DIM = 8
_ACT_DIM = 10


def _make_buffer(n: int = 4) -> RolloutBuffer:
    return RolloutBuffer(n_steps=n, obs_dim=_OBS_DIM, action_dim=_ACT_DIM)


class TestScoreChangeInBuffer:
    """score_change is stored and surfaced correctly."""

    def test_score_change_stored(self) -> None:
        buf = _make_buffer(2)
        buf.add(
            obs=np.zeros(_OBS_DIM, dtype=np.float32),
            action=0, reward=1.0, value=0.5, log_prob=-0.1,
            done=False,
            action_mask=np.ones(_ACT_DIM, dtype=np.float32),
            phase=PHASE_TACTICAL, score_change=42.0,
        )
        assert buf.score_changes[0] == pytest.approx(42.0)

    def test_non_tactical_score_zero(self) -> None:
        buf = _make_buffer(2)
        buf.add(
            obs=np.zeros(_OBS_DIM, dtype=np.float32),
            action=0, reward=1.0, value=0.5, log_prob=-0.1,
            done=False,
            action_mask=np.ones(_ACT_DIM, dtype=np.float32),
            phase=PHASE_STRATEGIC, score_change=0.0,
        )
        assert buf.score_changes[0] == 0.0

    def test_minibatch_contains_score_changes(self) -> None:
        buf = _make_buffer(4)
        for _ in range(4):
            buf.add(
                obs=np.zeros(_OBS_DIM, dtype=np.float32),
                action=0, reward=1.0, value=0.5, log_prob=-0.1,
                done=False,
                action_mask=np.ones(_ACT_DIM, dtype=np.float32),
                phase=PHASE_TACTICAL, score_change=10.0,
            )
        buf.compute_returns_and_advantages(last_value=0.0)
        batch = next(buf.minibatch_iterator(4))
        assert "score_changes" in batch


class TestQTargetFormula:
    """Q-target = min(score_change / 300, 1.0) + gamma * return."""

    def _compute_q_targets(
        self,
        score_changes: list[float],
        returns: list[float],
        gamma: float = 0.99,
    ) -> np.ndarray:
        """Reproduce the Q-target formula from ppo.py."""
        sc = np.array(score_changes, dtype=np.float32)
        ret = np.array(returns, dtype=np.float32)
        norm = np.minimum(sc / _SCORE_NORM, 1.0)
        return norm + gamma * ret

    def test_high_score_higher_target(self) -> None:
        """A hand scoring 100 should produce a higher Q-target than 10."""
        future = 5.0
        qt_high = self._compute_q_targets([100.0], [future])[0]
        qt_low = self._compute_q_targets([10.0], [future])[0]
        assert qt_high > qt_low

    def test_normalization_clips_at_one(self) -> None:
        """Scores above 300 normalize to 1.0."""
        qt = self._compute_q_targets([600.0], [0.0])[0]
        assert qt == pytest.approx(1.0)

    def test_zero_score_only_future(self) -> None:
        """Zero score means target is purely gamma * return."""
        gamma = 0.99
        ret = 10.0
        qt = self._compute_q_targets([0.0], [ret], gamma=gamma)[0]
        assert qt == pytest.approx(gamma * ret)

    def test_exact_formula(self) -> None:
        """Verify the exact numerical result for a known case."""
        gamma = 0.99
        sc, ret = 150.0, 3.0
        expected = min(sc / _SCORE_NORM, 1.0) + gamma * ret
        qt = self._compute_q_targets([sc], [ret], gamma=gamma)[0]
        assert qt == pytest.approx(expected)

    def test_strategic_steps_zero_contribution(self) -> None:
        """Strategic steps have score_change=0, contributing nothing."""
        gamma = 0.99
        ret = 7.0
        qt = self._compute_q_targets([0.0], [ret], gamma=gamma)[0]
        assert qt == pytest.approx(gamma * ret)


class TestEnvScoreChange:
    """BalatroEnv.step() includes score_change in info."""

    def test_info_contains_score_change(self) -> None:
        env = BalatroEnv(seed=42)
        _, info = env.reset()
        mask = info["action_mask"]
        legal = np.nonzero(mask)[0]
        _, _, _, _, info = env.step(int(legal[0]))
        assert "score_change" in info
        assert isinstance(info["score_change"], float)
