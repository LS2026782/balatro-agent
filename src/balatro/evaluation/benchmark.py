"""Seeded benchmark runner for reproducible agent evaluation.

Provides ``BenchmarkRunner`` which evaluates an agent across all 15
deck types with configurable seeds, producing ``BenchmarkResults``
and ``MatchResult`` outcomes.
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from balatro.engine.models import DeckType, GamePhase
from balatro.env.action_space import TOTAL_ACTIONS, compute_action_mask
from balatro.env.balatro_env import BalatroEnv
from balatro.env.curriculum import CurriculumWrapper
from balatro.env.wrappers import FlattenObservation
from balatro.evaluation.metrics import (
    BenchmarkResults,
    MatchResult,
    RunResult,
)


class Agent(Protocol):
    """Minimal protocol for an agent that can select actions."""

    def select_action(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray,
        *,
        deterministic: bool = False,
    ) -> tuple[int, float]:
        """Return ``(action_index, log_prob)``."""
        ...


class RandomAgent:
    """Uniformly random agent that respects the action mask.

    Useful as a baseline and for testing the benchmark harness
    without a trained model.
    """

    def __init__(self, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed)

    def select_action(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray,
        *,
        deterministic: bool = False,
    ) -> tuple[int, float]:
        """Pick a random legal action."""
        legal = np.nonzero(action_mask)[0]
        if len(legal) == 0:
            return 0, 0.0
        idx = self._rng.choice(legal)
        log_prob = -float(np.log(len(legal)))
        return int(idx), log_prob


class BenchmarkRunner:
    """Run seeded evaluations across all 15 decks.

    Parameters
    ----------
    agent:
        Any object implementing the ``Agent`` protocol.
    n_seeds:
        Number of seeds to evaluate per deck type.
    max_steps:
        Safety cap on the number of environment steps per game
        to prevent infinite loops.
    """

    def __init__(
        self,
        agent: Agent,
        n_seeds: int = 100,
        max_steps: int = 5000,
        difficulty: float = 1.0,
    ) -> None:
        self.agent = agent
        self.n_seeds = n_seeds
        self.seeds = list(range(n_seeds))
        self.max_steps = max_steps
        self.difficulty = difficulty

    def run_full_benchmark(self) -> BenchmarkResults:
        """Run the agent across all decks and seeds."""
        results: dict[DeckType, list[RunResult]] = {}
        for deck_type in DeckType:
            deck_results: list[RunResult] = []
            for seed in self.seeds:
                result = self.run_single_game(deck_type, seed)
                deck_results.append(result)
            results[deck_type] = deck_results
        return BenchmarkResults(per_deck=results)

    def run_best_of_five(
        self,
        deck_type: DeckType,
        seeds: list[int],
    ) -> MatchResult:
        """Run a best-of-five match on specified seeds.

        Parameters
        ----------
        deck_type:
            The deck to evaluate.
        seeds:
            Exactly 5 seeds for the 5 games.

        Returns
        -------
        MatchResult with win/loss counts and match outcome.
        """
        assert len(seeds) == 5, "Best-of-five requires exactly 5 seeds"
        wins = 0
        for seed in seeds:
            result = self.run_single_game(deck_type, seed)
            if result.won:
                wins += 1
        return MatchResult(
            wins=wins, losses=5 - wins, won_match=wins >= 3,
        )

    def run_single_game(
        self,
        deck_type: DeckType,
        seed: int,
    ) -> RunResult:
        """Play a full game with the agent and return the result.

        Parameters
        ----------
        deck_type:
            Which deck to use.
        seed:
            RNG seed for the environment.

        Returns
        -------
        RunResult capturing all outcome information.
        """
        env = BalatroEnv(deck_type=deck_type, seed=seed)
        game_env: BalatroEnv | CurriculumWrapper = env
        if self.difficulty < 1.0:
            game_env = CurriculumWrapper(env, difficulty=self.difficulty)
        wrapped = FlattenObservation(game_env)

        if hasattr(self.agent, "set_env"):
            self.agent.set_env(env)  # type: ignore[union-attr]

        obs, info = wrapped.reset(seed=seed)
        action_mask = info.get(
            "action_mask",
            np.ones(TOTAL_ACTIONS, dtype=np.float32),
        )

        ante_scores: dict[int, int] = {}
        total_rounds = 0
        done = False
        won = False

        for _ in range(self.max_steps):
            action, _ = self.agent.select_action(
                obs, action_mask, deterministic=True,
            )
            obs, reward, terminated, truncated, info = wrapped.step(action)
            action_mask = info.get(
                "action_mask",
                np.ones(TOTAL_ACTIONS, dtype=np.float32),
            )
            done = terminated or truncated

            state = env.game  # type: ignore[union-attr]
            if state is not None:
                gs = state.state_manager.state
                ante = gs.current_ante
                score = gs.current_score
                if ante not in ante_scores or score > ante_scores[ante]:
                    ante_scores[ante] = score
                total_rounds = gs.round_number

            if done:
                won = info.get("won", False)
                break

        state = env.game  # type: ignore[union-attr]
        if state is not None:
            gs = state.state_manager.state
            final_ante = gs.current_ante
            final_score = gs.current_score
        else:
            final_ante = 1
            final_score = 0

        return RunResult(
            deck_type=deck_type,
            seed=seed,
            won=won,
            final_ante=final_ante,
            final_score=final_score,
            total_rounds=total_rounds,
            ante_scores=ante_scores,
        )
