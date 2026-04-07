"""Curriculum learning wrapper for progressive difficulty scaling.

``CurriculumWrapper`` sits between ``BalatroEnv`` and
``FlattenObservation`` in the wrapper stack, intercepting ``GameState``
after each ``reset()`` and ``step()`` to scale blind targets down by a
configurable difficulty factor.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from balatro.env.balatro_env import BalatroEnv

_MIN_BLIND_TARGET = 10


class CurriculumWrapper(gym.Wrapper):  # type: ignore[type-arg]
    """Scale blind targets to create an easier-to-harder curriculum.

    Parameters
    ----------
    env:
        A ``BalatroEnv`` instance (unwrapped).
    difficulty:
        Scaling factor in ``[0.0, 1.0]``.  ``0.1`` means 10 % of normal
        blind targets; ``1.0`` is full difficulty.
    """

    def __init__(
        self,
        env: BalatroEnv,
        difficulty: float = 1.0,
    ) -> None:
        super().__init__(env)
        self._difficulty = float(np.clip(difficulty, 0.0, 1.0))

    def __getattr__(self, name: str) -> Any:
        """Delegate attribute access to the inner environment."""
        return getattr(self.env, name)

    @property
    def difficulty(self) -> float:
        """Current difficulty factor."""
        return self._difficulty

    def set_difficulty(self, value: float) -> None:
        """Update the difficulty factor (clamped to ``[0, 1]``)."""
        self._difficulty = float(np.clip(value, 0.0, 1.0))

    def auto_curriculum(
        self,
        win_history: list[bool],
        threshold: float = 0.8,
        increment: float = 0.1,
    ) -> float:
        """Optionally raise difficulty based on recent win rate.

        If the win rate over the last 100 entries of *win_history*
        exceeds *threshold*, difficulty increases by *increment*
        (capped at 1.0).

        Returns the (possibly updated) difficulty value.
        """
        recent = win_history[-100:]
        if len(recent) == 0:
            return self._difficulty
        win_rate = sum(recent) / len(recent)
        if win_rate > threshold:
            self._difficulty = min(self._difficulty + increment, 1.0)
        return self._difficulty

    def _scale_blind_target(self) -> None:
        """Apply the difficulty factor to the inner env's blind target."""
        inner: BalatroEnv = self.env  # type: ignore[assignment]
        if inner.game is None:
            return
        state = inner.game.state_manager.state
        scaled = int(state.blind_target * self._difficulty)
        state.blind_target = max(scaled, _MIN_BLIND_TARGET)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Reset and scale the blind target."""
        obs, info = self.env.reset(seed=seed, options=options)
        self._scale_blind_target()
        return obs, info

    def step(
        self,
        action: int,
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Step the inner env and scale the blind target."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._scale_blind_target()
        return obs, reward, terminated, truncated, info
