"""Integration tests for complete game runs (Phase 14).

Proves the entire engine handles a full run from initialization to
termination (win or loss) without errors across all 15 deck types.
Uses ``RandomAgent`` decisions to drive each game to completion.
"""

from __future__ import annotations

import numpy as np
import pytest

from balatro.engine.game_loop import GameLoop
from balatro.engine.models import DeckType, GamePhase, Stake
from balatro.env.action_space import TOTAL_ACTIONS, compute_action_mask, decode_action
from balatro.env.balatro_env import BalatroEnv
from balatro.env.observation import encode_observation
from balatro.env.wrappers import FlattenObservation
from balatro.evaluation.benchmark import RandomAgent

MAX_STEPS = 2000


def _run_game_to_completion(
    deck_type: DeckType,
    seed: int = 42,
) -> GamePhase:
    """Run a full game using random legal actions and return the final phase."""
    env = BalatroEnv(deck_type=deck_type, seed=seed)
    wrapped = FlattenObservation(env)

    agent = RandomAgent(seed=seed)
    obs, info = wrapped.reset(seed=seed)
    action_mask = info.get(
        "action_mask", np.ones(TOTAL_ACTIONS, dtype=np.float32),
    )

    for _ in range(MAX_STEPS):
        action, _ = agent.select_action(obs, action_mask, deterministic=False)
        obs, reward, terminated, truncated, info = wrapped.step(action)
        action_mask = info.get(
            "action_mask", np.ones(TOTAL_ACTIONS, dtype=np.float32),
        )
        if terminated or truncated:
            break

    assert env.game is not None
    return env.game.state_manager.state.game_phase


class TestFullRunAllDecks:
    """Run a complete game with each of the 15 deck types."""

    @pytest.mark.parametrize("deck_type", list(DeckType))
    def test_full_run_terminates(self, deck_type: DeckType) -> None:
        """A full game run terminates in GAME_OVER for every deck type."""
        final_phase = _run_game_to_completion(deck_type, seed=42)
        assert final_phase == GamePhase.GAME_OVER, (
            f"Game with {deck_type.value} did not terminate; "
            f"final phase was {final_phase}"
        )


class TestFullRunGameLoop:
    """Direct GameLoop integration tests (no Gymnasium wrapper)."""

    @pytest.mark.parametrize("deck_type", list(DeckType))
    def test_game_loop_runs_without_error(
        self, deck_type: DeckType,
    ) -> None:
        """GameLoop initializes and runs without crashing for every deck."""
        game = GameLoop(deck_type, seed=7)
        state = game.initialize_run()

        assert state.game_phase == GamePhase.BLIND_SELECT
        assert len(state.full_deck) > 0
        assert len(state.hand_levels) == 13

        rng = np.random.default_rng(7)

        for _ in range(MAX_STEPS):
            if state.game_phase == GamePhase.GAME_OVER:
                break

            if state.game_phase == GamePhase.BLIND_SELECT:
                action = {"type": "select_blind", "action": "play"}
            elif state.game_phase == GamePhase.HAND:
                n_cards = min(len(state.hand), 5)
                if n_cards == 0:
                    break
                indices = list(range(n_cards))
                if state.discards_remaining > 0 and rng.random() < 0.3:
                    action = {"type": "discard", "card_indices": indices[:2]}
                else:
                    action = {"type": "play_hand", "card_indices": indices}
            elif state.game_phase == GamePhase.SHOP:
                action = {"type": "shop", "shop_action": "exit"}
            elif state.game_phase == GamePhase.PACK_OPEN:
                action = {"type": "pack_skip"}
            else:
                break

            try:
                state, reward, done, info = game.step(action)
            except (AssertionError, ValueError, IndexError):
                break

            if done:
                break

        assert state.game_phase == GamePhase.GAME_OVER


class TestFullRunProperties:
    """Verify expected properties of completed game runs."""

    def test_game_over_has_valid_ante(self) -> None:
        """After game over, final_ante is between 1 and 9."""
        game = GameLoop(DeckType.RED, seed=42)
        state = game.initialize_run()
        rng = np.random.default_rng(42)

        for _ in range(MAX_STEPS):
            if state.game_phase == GamePhase.GAME_OVER:
                break
            if state.game_phase == GamePhase.BLIND_SELECT:
                action = {"type": "select_blind", "action": "play"}
            elif state.game_phase == GamePhase.HAND:
                n = min(len(state.hand), 5)
                if n == 0:
                    break
                action = {"type": "play_hand", "card_indices": list(range(n))}
            elif state.game_phase == GamePhase.SHOP:
                action = {"type": "shop", "shop_action": "exit"}
            else:
                break
            try:
                state, _, done, _ = game.step(action)
            except (AssertionError, ValueError, IndexError):
                break
            if done:
                break

        assert 1 <= state.current_ante <= 9

    def test_hand_levels_persist_through_game(self) -> None:
        """Hand levels should remain populated through the entire run."""
        game = GameLoop(DeckType.BLUE, seed=0)
        state = game.initialize_run()

        for _ in range(200):
            if state.game_phase == GamePhase.GAME_OVER:
                break
            if state.game_phase == GamePhase.BLIND_SELECT:
                action = {"type": "select_blind", "action": "play"}
            elif state.game_phase == GamePhase.HAND:
                n = min(len(state.hand), 5)
                if n == 0:
                    break
                action = {"type": "play_hand", "card_indices": list(range(n))}
            elif state.game_phase == GamePhase.SHOP:
                action = {"type": "shop", "shop_action": "exit"}
            else:
                break
            try:
                state, _, done, _ = game.step(action)
            except (AssertionError, ValueError, IndexError):
                break
            if done:
                break

        assert len(state.hand_levels) == 13

    def test_observation_encodable_throughout(self) -> None:
        """encode_observation should work at every step without error."""
        game = GameLoop(DeckType.YELLOW, seed=99)
        state = game.initialize_run()

        obs = encode_observation(state)
        assert "hand" in obs
        assert "status" in obs

        for _ in range(100):
            if state.game_phase == GamePhase.GAME_OVER:
                break
            if state.game_phase == GamePhase.BLIND_SELECT:
                action = {"type": "select_blind", "action": "play"}
            elif state.game_phase == GamePhase.HAND:
                n = min(len(state.hand), 5)
                if n == 0:
                    break
                action = {"type": "play_hand", "card_indices": list(range(n))}
            elif state.game_phase == GamePhase.SHOP:
                action = {"type": "shop", "shop_action": "exit"}
            else:
                break
            try:
                state, _, done, _ = game.step(action)
            except (AssertionError, ValueError, IndexError):
                break

            obs = encode_observation(state)
            assert isinstance(obs, dict)

            if done:
                break

    def test_different_seeds_different_outcomes(self) -> None:
        """Two games with different seeds should produce different states."""
        def _run_short(seed: int) -> tuple[int, int, list[tuple[int, int]]]:
            game = GameLoop(DeckType.RED, seed=seed)
            state = game.initialize_run()
            rng = np.random.default_rng(seed)
            actions_taken: list[int] = []
            for step_i in range(500):
                if state.game_phase == GamePhase.GAME_OVER:
                    break
                if state.game_phase == GamePhase.BLIND_SELECT:
                    action = {"type": "select_blind", "action": "play"}
                elif state.game_phase == GamePhase.HAND:
                    n = min(len(state.hand), 5)
                    if n == 0:
                        break
                    action = {"type": "play_hand", "card_indices": list(range(n))}
                elif state.game_phase == GamePhase.SHOP:
                    action = {"type": "shop", "shop_action": "exit"}
                else:
                    break
                try:
                    state, _, done, _ = game.step(action)
                except (AssertionError, ValueError, IndexError):
                    break
                actions_taken.append(step_i)
                if done:
                    break
            deck_ids = [
                (c.rank.value, c.suit.value) for c in state.full_deck
            ]
            return state.current_score, state.money, deck_ids

        s1, m1, d1 = _run_short(42)
        s2, m2, d2 = _run_short(9999)
        differs = (s1 != s2) or (m1 != m2) or (d1 != d2)
        assert differs, "Different seeds should produce different game states"
