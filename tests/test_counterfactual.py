"""Tests for counterfactual scoring and the CounterfactualBuffer."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from balatro.agent.buffers import CounterfactualBuffer
from balatro.engine.constants import HAND_BASE_VALUES
from balatro.engine.models import (
    Card,
    HandLevel,
    HandType,
    Rank,
    Suit,
)
from balatro.engine.scoring import score_hand_hypothetical


def _make_hand_levels() -> dict[HandType, HandLevel]:
    """Build default hand levels at level 1."""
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


class TestScoreHandHypothetical:
    """Tests for the pure hypothetical scoring function."""

    def test_empty_cards_returns_zero(self) -> None:
        assert score_hand_hypothetical([], _make_hand_levels()) == 0

    def test_single_high_card(self) -> None:
        cards = [Card(rank=Rank.ACE, suit=Suit.SPADES)]
        levels = _make_hand_levels()
        score = score_hand_hypothetical(cards, levels)
        # HIGH_CARD: base 5 chips + 1 mult, Ace = 11 chips
        # total = (5 + 11) * 1 = 16
        assert score == 16

    def test_pair_scores_higher_than_high_card(self) -> None:
        levels = _make_hand_levels()
        high_card = [Card(rank=Rank.ACE, suit=Suit.SPADES)]
        pair = [
            Card(rank=Rank.KING, suit=Suit.SPADES),
            Card(rank=Rank.KING, suit=Suit.HEARTS),
        ]
        hc_score = score_hand_hypothetical(high_card, levels)
        pair_score = score_hand_hypothetical(pair, levels)
        assert pair_score > hc_score

    def test_flush_scores_higher_than_pair(self) -> None:
        levels = _make_hand_levels()
        pair = [
            Card(rank=Rank.TWO, suit=Suit.SPADES),
            Card(rank=Rank.TWO, suit=Suit.HEARTS),
        ]
        flush = [
            Card(rank=Rank.TWO, suit=Suit.HEARTS),
            Card(rank=Rank.FIVE, suit=Suit.HEARTS),
            Card(rank=Rank.SEVEN, suit=Suit.HEARTS),
            Card(rank=Rank.NINE, suit=Suit.HEARTS),
            Card(rank=Rank.JACK, suit=Suit.HEARTS),
        ]
        pair_score = score_hand_hypothetical(pair, levels)
        flush_score = score_hand_hypothetical(flush, levels)
        assert flush_score > pair_score

    def test_four_of_a_kind_scores_high(self) -> None:
        levels = _make_hand_levels()
        four_kind = [
            Card(rank=Rank.TEN, suit=Suit.SPADES),
            Card(rank=Rank.TEN, suit=Suit.HEARTS),
            Card(rank=Rank.TEN, suit=Suit.CLUBS),
            Card(rank=Rank.TEN, suit=Suit.DIAMONDS),
        ]
        score = score_hand_hypothetical(four_kind, levels)
        # FOUR_OF_A_KIND: base 60 chips + 7 mult, 4 Tens = 40 chips
        # total = (60 + 40) * 7 = 700
        assert score == 700

    def test_does_not_mutate_levels(self) -> None:
        levels = _make_hand_levels()
        orig_pair_level = levels[HandType.PAIR].level
        cards = [
            Card(rank=Rank.KING, suit=Suit.SPADES),
            Card(rank=Rank.KING, suit=Suit.HEARTS),
        ]
        score_hand_hypothetical(cards, levels)
        assert levels[HandType.PAIR].level == orig_pair_level

    def test_upgraded_hand_level_increases_score(self) -> None:
        levels = _make_hand_levels()
        cards = [
            Card(rank=Rank.KING, suit=Suit.SPADES),
            Card(rank=Rank.KING, suit=Suit.HEARTS),
        ]
        base = score_hand_hypothetical(cards, levels)
        levels[HandType.PAIR].level = 5
        upgraded = score_hand_hypothetical(cards, levels)
        assert upgraded > base


class TestCounterfactualBuffer:
    """Tests for the CounterfactualBuffer container."""

    def test_add_and_len(self) -> None:
        buf = CounterfactualBuffer()
        assert len(buf) == 0
        buf.add(
            obs=np.zeros(10, dtype=np.float32),
            combo_vector=np.ones(8, dtype=np.float32),
            mode=0,
            q_target=0.5,
        )
        assert len(buf) == 1

    def test_reset_clears(self) -> None:
        buf = CounterfactualBuffer()
        for _ in range(5):
            buf.add(
                obs=np.zeros(10, dtype=np.float32),
                combo_vector=np.zeros(8, dtype=np.float32),
                mode=0,
                q_target=0.1,
            )
        assert len(buf) == 5
        buf.reset()
        assert len(buf) == 0

    def test_as_tensors_shapes(self) -> None:
        buf = CounterfactualBuffer()
        obs_dim = 16
        for i in range(7):
            buf.add(
                obs=np.random.randn(obs_dim).astype(np.float32),
                combo_vector=np.random.randint(0, 2, 8).astype(np.float32),
                mode=i % 2,
                q_target=float(i) * 0.1,
            )
        obs, combos, modes, targets = buf.as_tensors()
        assert obs.shape == (7, obs_dim)
        assert combos.shape == (7, 8)
        assert modes.shape == (7, 1)
        assert targets.shape == (7,)

    def test_as_tensors_values(self) -> None:
        buf = CounterfactualBuffer()
        buf.add(
            obs=np.array([1.0, 2.0], dtype=np.float32),
            combo_vector=np.array([1, 0, 1, 0, 0, 0, 0, 0], dtype=np.float32),
            mode=1,
            q_target=0.75,
        )
        obs, combos, modes, targets = buf.as_tensors()
        assert torch.allclose(obs[0], torch.tensor([1.0, 2.0]))
        assert combos[0, 0] == 1.0
        assert combos[0, 2] == 1.0
        assert modes[0, 0] == 1.0
        assert targets[0].item() == pytest.approx(0.75)


class TestCounterfactualIntegration:
    """Integration tests for counterfactual generation in PPO."""

    def test_ppo_trainer_has_counterfactual_buffer(self) -> None:
        """PPOTrainer exposes a CounterfactualBuffer."""
        from balatro.agent.networks import BalatroActorCritic, TacticalQNetwork
        from balatro.agent.ppo import PPOTrainer
        from balatro.env.balatro_env import BalatroEnv
        from balatro.env.wrappers import FlattenObservation

        env = FlattenObservation(BalatroEnv(seed=0))
        obs_dim = int(np.prod(env.observation_space.shape))
        action_dim = int(env.action_space.n)
        net = BalatroActorCritic(obs_dim=obs_dim, action_dim=action_dim)
        q_net = TacticalQNetwork(obs_dim=obs_dim)
        trainer = PPOTrainer(
            env, net, n_steps=32, q_network=q_net,
        )
        assert isinstance(trainer.counterfactual_buffer, CounterfactualBuffer)

    def test_rollout_populates_counterfactual_buffer(self) -> None:
        """After a rollout with Q-network, counterfactual buffer is non-empty."""
        from balatro.agent.networks import BalatroActorCritic, TacticalQNetwork
        from balatro.agent.ppo import PPOTrainer
        from balatro.env.balatro_env import BalatroEnv
        from balatro.env.wrappers import FlattenObservation

        env = FlattenObservation(BalatroEnv(seed=42))
        obs_dim = int(np.prod(env.observation_space.shape))
        action_dim = int(env.action_space.n)
        net = BalatroActorCritic(obs_dim=obs_dim, action_dim=action_dim)
        q_net = TacticalQNetwork(obs_dim=obs_dim)
        trainer = PPOTrainer(
            env, net, n_steps=64, q_network=q_net,
        )
        trainer.collect_rollout()
        assert len(trainer.counterfactual_buffer) > 0

    def test_update_with_counterfactuals_runs(self) -> None:
        """A full PPO update with counterfactual data doesn't crash."""
        from balatro.agent.networks import BalatroActorCritic, TacticalQNetwork
        from balatro.agent.ppo import PPOTrainer
        from balatro.env.balatro_env import BalatroEnv
        from balatro.env.wrappers import FlattenObservation

        env = FlattenObservation(BalatroEnv(seed=42))
        obs_dim = int(np.prod(env.observation_space.shape))
        action_dim = int(env.action_space.n)
        net = BalatroActorCritic(obs_dim=obs_dim, action_dim=action_dim)
        q_net = TacticalQNetwork(obs_dim=obs_dim)
        trainer = PPOTrainer(
            env, net, n_steps=64, batch_size=32,
            n_epochs=2, q_network=q_net,
        )
        buffer = trainer.collect_rollout()
        metrics = trainer.update(buffer)
        assert "q_loss" in metrics
        assert np.isfinite(metrics["q_loss"])
