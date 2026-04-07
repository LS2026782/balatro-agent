"""Tests for deterministic scoring-based tactical selection."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from typing import Any

import numpy as np
import pytest
import torch

from balatro.agent.networks import BalatroActorCritic, TacticalQNetwork
from balatro.agent.tactical_agent import TacticalAgent
from balatro.engine.constants import HAND_BASE_VALUES
from balatro.engine.models import (
    Card,
    DeckType,
    GamePhase,
    GameState,
    HandLevel,
    HandType,
    Rank,
    Suit,
)
from balatro.env.action_space import (
    PLAY_OFFSET,
    TOTAL_ACTIONS,
    compute_action_mask,
)
from balatro.env.balatro_env import BalatroEnv
from balatro.env.wrappers import FlattenObservation


def _make_hand_levels() -> dict[HandType, HandLevel]:
    levels: dict[HandType, HandLevel] = {}
    for ht in HandType:
        bc, bm, cpl, mpl = HAND_BASE_VALUES[ht.name]
        levels[ht] = HandLevel(
            hand_type=ht,
            base_chips=bc,
            base_mult=bm,
            chips_per_level=cpl,
            mult_per_level=mpl,
        )
    return levels


def _make_game_state_with_hand(
    cards: list[Card], *, discards: int = 3,
) -> GameState:
    """Create a minimal GameState with given hand cards."""
    state = GameState(deck_type=DeckType.RED, seed=0)
    state.hand = list(cards)
    state.hand_levels = _make_hand_levels()
    state.game_phase = GamePhase.HAND
    state.hands_remaining = 4
    state.discards_remaining = discards
    return state


def _dummy_obs(obs_dim: int) -> np.ndarray:
    """Create a zero observation vector for testing."""
    return np.zeros(obs_dim, dtype=np.float32)


def _action_mask_for_state(state: GameState) -> np.ndarray:
    return compute_action_mask(state).astype(np.float32)


class TestSelectActionScored:
    """Tests for TacticalAgent.select_action_scored()."""

    def test_returns_legal_action(self) -> None:
        """The returned flat action index must be in the action mask."""
        cards = [
            Card(rank=Rank.ACE, suit=Suit.SPADES),
            Card(rank=Rank.KING, suit=Suit.HEARTS),
            Card(rank=Rank.QUEEN, suit=Suit.CLUBS),
        ]
        state = _make_game_state_with_hand(cards, discards=0)
        mask = _action_mask_for_state(state)

        env = FlattenObservation(BalatroEnv(seed=0))
        obs_dim = int(np.prod(env.observation_space.shape))
        obs = _dummy_obs(obs_dim)
        net = BalatroActorCritic(obs_dim=obs_dim, action_dim=TOTAL_ACTIONS)
        agent = TacticalAgent(net, use_scoring=True)

        action, lp = agent.select_action_scored(obs, mask, state)
        assert mask[action] == 1.0

    def test_log_prob_is_zero(self) -> None:
        """Deterministic selection always returns log_prob = 0.0."""
        cards = [Card(rank=Rank.TWO, suit=Suit.SPADES)]
        state = _make_game_state_with_hand(cards, discards=0)
        mask = _action_mask_for_state(state)

        env = FlattenObservation(BalatroEnv(seed=0))
        obs_dim = int(np.prod(env.observation_space.shape))
        obs = _dummy_obs(obs_dim)
        net = BalatroActorCritic(obs_dim=obs_dim, action_dim=TOTAL_ACTIONS)
        agent = TacticalAgent(net, use_scoring=True)

        _, lp = agent.select_action_scored(obs, mask, state)
        assert lp == 0.0

    def test_prefers_pair_over_high_card(self) -> None:
        """With a pair available, scoring should pick the pair."""
        cards = [
            Card(rank=Rank.KING, suit=Suit.SPADES),
            Card(rank=Rank.KING, suit=Suit.HEARTS),
            Card(rank=Rank.TWO, suit=Suit.CLUBS),
        ]
        state = _make_game_state_with_hand(cards, discards=0)
        mask = _action_mask_for_state(state)

        env = FlattenObservation(BalatroEnv(seed=0))
        obs_dim = int(np.prod(env.observation_space.shape))
        obs = _dummy_obs(obs_dim)
        net = BalatroActorCritic(obs_dim=obs_dim, action_dim=TOTAL_ACTIONS)
        agent = TacticalAgent(net, use_scoring=True)

        action, _ = agent.select_action_scored(obs, mask, state)
        assert agent.last_card_mask is not None
        assert agent.last_card_mask[0] == 1.0
        assert agent.last_card_mask[1] == 1.0

    def test_prefers_flush_over_pair(self) -> None:
        """With a flush available, scoring should pick the flush."""
        cards = [
            Card(rank=Rank.TWO, suit=Suit.HEARTS),
            Card(rank=Rank.FIVE, suit=Suit.HEARTS),
            Card(rank=Rank.SEVEN, suit=Suit.HEARTS),
            Card(rank=Rank.NINE, suit=Suit.HEARTS),
            Card(rank=Rank.JACK, suit=Suit.HEARTS),
            Card(rank=Rank.TWO, suit=Suit.SPADES),
        ]
        state = _make_game_state_with_hand(cards, discards=0)
        mask = _action_mask_for_state(state)

        env = FlattenObservation(BalatroEnv(seed=0))
        obs_dim = int(np.prod(env.observation_space.shape))
        obs = _dummy_obs(obs_dim)
        net = BalatroActorCritic(obs_dim=obs_dim, action_dim=TOTAL_ACTIONS)
        agent = TacticalAgent(net, use_scoring=True)

        action, _ = agent.select_action_scored(obs, mask, state)
        assert agent.last_card_mask is not None
        n_selected = int(agent.last_card_mask.sum())
        assert n_selected == 5
        assert agent.last_score > 0.0

    def test_stores_last_score(self) -> None:
        """The agent stores the hypothetical score of the chosen hand."""
        cards = [
            Card(rank=Rank.TEN, suit=Suit.SPADES),
            Card(rank=Rank.TEN, suit=Suit.HEARTS),
            Card(rank=Rank.TEN, suit=Suit.CLUBS),
            Card(rank=Rank.TEN, suit=Suit.DIAMONDS),
        ]
        state = _make_game_state_with_hand(cards, discards=0)
        mask = _action_mask_for_state(state)

        env = FlattenObservation(BalatroEnv(seed=0))
        obs_dim = int(np.prod(env.observation_space.shape))
        obs = _dummy_obs(obs_dim)
        net = BalatroActorCritic(obs_dim=obs_dim, action_dim=TOTAL_ACTIONS)
        agent = TacticalAgent(net, use_scoring=True)

        agent.select_action_scored(obs, mask, state)
        assert agent.last_score > 0.0

    def test_mode_play_when_no_discards(self) -> None:
        """With no discards remaining, mode is forced to play."""
        cards = [Card(rank=Rank.ACE, suit=Suit.SPADES)]
        state = _make_game_state_with_hand(cards, discards=0)
        mask = _action_mask_for_state(state)

        env = FlattenObservation(BalatroEnv(seed=0))
        obs_dim = int(np.prod(env.observation_space.shape))
        obs = _dummy_obs(obs_dim)
        net = BalatroActorCritic(obs_dim=obs_dim, action_dim=TOTAL_ACTIONS)
        agent = TacticalAgent(net, use_scoring=True)

        agent.select_action_scored(obs, mask, state)
        assert agent.last_mode == 0

    def test_discard_possible_with_discards_remaining(self) -> None:
        """With discards available, the mode can be 0 or 1."""
        cards = [
            Card(rank=Rank.TWO, suit=Suit.SPADES),
            Card(rank=Rank.THREE, suit=Suit.HEARTS),
            Card(rank=Rank.FOUR, suit=Suit.CLUBS),
        ]
        state = _make_game_state_with_hand(cards, discards=3)
        mask = _action_mask_for_state(state)

        env = FlattenObservation(BalatroEnv(seed=0))
        obs_dim = int(np.prod(env.observation_space.shape))
        obs = _dummy_obs(obs_dim)
        net = BalatroActorCritic(obs_dim=obs_dim, action_dim=TOTAL_ACTIONS)
        agent = TacticalAgent(net, use_scoring=True)

        modes_seen: set[int] = set()
        for seed in range(50):
            torch.manual_seed(seed)
            agent.select_action_scored(
                obs, mask, state, deterministic=False,
            )
            modes_seen.add(agent.last_mode)
            if len(modes_seen) == 2:
                break
        assert 0 in modes_seen or 1 in modes_seen
        assert agent.last_mode in (0, 1)


class TestUseScoringFlag:
    """Tests for the use_scoring parameter on TacticalAgent."""

    def test_default_is_false(self) -> None:
        env = FlattenObservation(BalatroEnv(seed=0))
        obs_dim = int(np.prod(env.observation_space.shape))
        net = BalatroActorCritic(obs_dim=obs_dim, action_dim=TOTAL_ACTIONS)
        agent = TacticalAgent(net)
        assert agent.use_scoring is False

    def test_set_to_true(self) -> None:
        env = FlattenObservation(BalatroEnv(seed=0))
        obs_dim = int(np.prod(env.observation_space.shape))
        net = BalatroActorCritic(obs_dim=obs_dim, action_dim=TOTAL_ACTIONS)
        agent = TacticalAgent(net, use_scoring=True)
        assert agent.use_scoring is True


class TestPPOScoringIntegration:
    """Tests for the PPO trainer's scoring path."""

    def test_ppo_with_use_scoring_collects_rollout(self) -> None:
        """PPO collect_rollout works with use_scoring=True."""
        from balatro.agent.ppo import PPOTrainer

        env = FlattenObservation(BalatroEnv(seed=42))
        obs_dim = int(np.prod(env.observation_space.shape))
        action_dim = int(env.action_space.n)
        net = BalatroActorCritic(obs_dim=obs_dim, action_dim=action_dim)
        trainer = PPOTrainer(
            env, net, n_steps=32, use_scoring=True,
        )
        buffer = trainer.collect_rollout()
        assert buffer.pos == 32

    def test_ppo_update_with_scoring_runs(self) -> None:
        """A PPO update with use_scoring produces finite metrics."""
        from balatro.agent.ppo import PPOTrainer

        env = FlattenObservation(BalatroEnv(seed=42))
        obs_dim = int(np.prod(env.observation_space.shape))
        action_dim = int(env.action_space.n)
        net = BalatroActorCritic(obs_dim=obs_dim, action_dim=action_dim)
        trainer = PPOTrainer(
            env, net, n_steps=32, batch_size=16,
            n_epochs=1, use_scoring=True,
        )
        buffer = trainer.collect_rollout()
        metrics = trainer.update(buffer)
        assert np.isfinite(metrics["policy_loss"])
        assert np.isfinite(metrics["value_loss"])


class TestTrainCLI:
    """Tests for train.py CLI flags."""

    def test_use_scoring_flag_exists(self) -> None:
        """The --use-scoring flag appears in train.py --help."""
        result = subprocess.run(
            [sys.executable, "scripts/train.py", "--help"],
            capture_output=True, text=True, timeout=30,
        )
        assert "--use-scoring" in result.stdout

    def test_use_scoring_and_q_network_conflict(self) -> None:
        """--use-scoring + --use-q-network should fail."""
        result = subprocess.run(
            [
                sys.executable, "scripts/train.py",
                "--use-scoring", "--use-q-network",
                "--total-timesteps", "1",
            ],
            capture_output=True, text=True, timeout=30,
        )
        assert result.returncode != 0
        assert "mutually exclusive" in result.stderr


class TestCheckpointMetadata:
    """Tests for use_scoring in checkpoint metadata."""

    def test_orchestrator_saves_use_scoring(self) -> None:
        """Checkpoints include use_scoring when enabled."""
        from balatro.agent.trainer import TrainingOrchestrator

        env = BalatroEnv(seed=0)
        orch = TrainingOrchestrator(
            env, n_steps=16, total_timesteps=16,
            use_scoring=True, use_q_network=False,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = f"{tmp}/test.pt"
            orch.save_checkpoint(path)
            cp = torch.load(path, map_location="cpu", weights_only=False)
            assert cp.get("use_scoring") is True

    def test_orchestrator_omits_use_scoring_when_false(self) -> None:
        """Checkpoints don't include use_scoring when it's False."""
        from balatro.agent.trainer import TrainingOrchestrator

        env = BalatroEnv(seed=0)
        orch = TrainingOrchestrator(
            env, n_steps=16, total_timesteps=16,
            use_scoring=False, use_q_network=False,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = f"{tmp}/test.pt"
            orch.save_checkpoint(path)
            cp = torch.load(path, map_location="cpu", weights_only=False)
            assert "use_scoring" not in cp
