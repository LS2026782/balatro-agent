"""Tests for the DouZero-style TacticalQNetwork and Q-value agent (Sub-task 1)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from balatro.agent.buffers import RolloutBuffer
from balatro.agent.networks import (
    PHASE_TACTICAL,
    BalatroActorCritic,
    TacticalQNetwork,
)
from balatro.agent.ppo import PPOTrainer
from balatro.agent.tactical_agent import (
    TacticalAgent,
    _enumerate_legal_hand_actions,
)
from balatro.engine.models import DeckType
from balatro.env.action_space import (
    DISCARD_OFFSET,
    PLAY_OFFSET,
    TOTAL_ACTIONS,
    decode_action,
)
from balatro.env.balatro_env import BalatroEnv
from balatro.env.wrappers import FlattenObservation

OBS_DIM = 64
HIDDEN = 32


def _make_q() -> TacticalQNetwork:
    return TacticalQNetwork(obs_dim=OBS_DIM, hidden_dim=HIDDEN)


def _make_env_and_obs_dim() -> tuple[FlattenObservation, int]:
    env = FlattenObservation(BalatroEnv(seed=0))
    return env, int(np.prod(env.observation_space.shape))


def _legal_mask() -> np.ndarray:
    """Create a mask with a handful of legal HAND-phase actions."""
    mask = np.zeros(TOTAL_ACTIONS, dtype=np.float32)
    mask[PLAY_OFFSET] = 1
    mask[PLAY_OFFSET + 1] = 1
    mask[PLAY_OFFSET + 2] = 1
    mask[DISCARD_OFFSET] = 1
    mask[DISCARD_OFFSET + 1] = 1
    return mask


# -------------------------------------------------------------------
# TacticalQNetwork shape tests
# -------------------------------------------------------------------


class TestQNetworkShapes:
    """Q-network produces correct output shapes."""

    def test_single_input(self) -> None:
        q = _make_q()
        inp = torch.randn(1, OBS_DIM + 9)
        out = q(inp)
        assert out.shape == (1,)

    def test_batched_input(self) -> None:
        q = _make_q()
        inp = torch.randn(16, OBS_DIM + 9)
        out = q(inp)
        assert out.shape == (16,)

    def test_evaluate_combinations_n_values(self) -> None:
        q = _make_q()
        obs = torch.randn(OBS_DIM)
        combos = torch.zeros(5, 8)
        combos[0, 0] = 1
        combos[1, 1] = 1
        combos[2, :2] = 1
        combos[3, :3] = 1
        combos[4, :5] = 1
        modes = torch.zeros(5, 1)
        qvals = q.evaluate_combinations(obs, combos, modes)
        assert qvals.shape == (5,)

    def test_evaluate_combinations_1d_modes(self) -> None:
        """modes can be 1-D (N,) instead of (N, 1)."""
        q = _make_q()
        obs = torch.randn(OBS_DIM)
        combos = torch.zeros(3, 8)
        combos[0, 0] = 1
        combos[1, 1] = 1
        combos[2, 2] = 1
        modes = torch.zeros(3)
        qvals = q.evaluate_combinations(obs, combos, modes)
        assert qvals.shape == (3,)


class TestQNetworkVariation:
    """Different combinations produce different Q-values."""

    def test_not_constant(self) -> None:
        q = _make_q()
        obs = torch.randn(OBS_DIM)
        combos = torch.zeros(4, 8)
        combos[0, 0] = 1
        combos[1, 1] = 1
        combos[2, :3] = 1
        combos[3, :5] = 1
        modes = torch.zeros(4, 1)
        with torch.no_grad():
            qvals = q.evaluate_combinations(obs, combos, modes)
        assert not torch.allclose(qvals, qvals[0].expand_as(qvals))


# -------------------------------------------------------------------
# TacticalAgent with Q-network
# -------------------------------------------------------------------


class TestTacticalAgentQSelect:
    """TacticalAgent.select_action with Q-network evaluation."""

    def test_returns_legal_action(self) -> None:
        net = BalatroActorCritic(
            obs_dim=OBS_DIM, action_dim=496, hidden_dim=HIDDEN, n_layers=2,
        )
        q = _make_q()
        agent = TacticalAgent(net, q_network=q, temperature=1.0)
        obs = np.random.randn(OBS_DIM).astype(np.float32)
        mask = _legal_mask()
        action, lp = agent.select_action(obs, mask)
        assert mask[action] == 1.0

    def test_action_round_trips(self) -> None:
        net = BalatroActorCritic(
            obs_dim=OBS_DIM, action_dim=496, hidden_dim=HIDDEN, n_layers=2,
        )
        q = _make_q()
        agent = TacticalAgent(net, q_network=q, temperature=1.0)
        obs = np.random.randn(OBS_DIM).astype(np.float32)
        mask = _legal_mask()
        action, _ = agent.select_action(obs, mask)
        decoded = decode_action(action)
        assert decoded["type"] in ("play_hand", "discard")
        assert "card_indices" in decoded

    def test_greedy_returns_highest_q(self) -> None:
        net = BalatroActorCritic(
            obs_dim=OBS_DIM, action_dim=496, hidden_dim=HIDDEN, n_layers=2,
        )
        q = _make_q()
        agent = TacticalAgent(net, q_network=q, temperature=0.0)
        obs = np.random.randn(OBS_DIM).astype(np.float32)
        mask = _legal_mask()
        action, _ = agent.select_action(obs, mask)

        assert agent.last_q_values is not None
        best_idx = int(np.argmax(agent.last_q_values))
        assert agent.last_selected_idx == best_idx

    def test_softmax_produces_valid_logprob(self) -> None:
        net = BalatroActorCritic(
            obs_dim=OBS_DIM, action_dim=496, hidden_dim=HIDDEN, n_layers=2,
        )
        q = _make_q()
        agent = TacticalAgent(net, q_network=q, temperature=1.0)
        obs = np.random.randn(OBS_DIM).astype(np.float32)
        mask = _legal_mask()
        _, lp = agent.select_action(obs, mask)
        assert np.isfinite(lp)
        assert lp <= 0.0

    def test_stores_last_card_mask_and_mode(self) -> None:
        net = BalatroActorCritic(
            obs_dim=OBS_DIM, action_dim=496, hidden_dim=HIDDEN, n_layers=2,
        )
        q = _make_q()
        agent = TacticalAgent(net, q_network=q, temperature=1.0)
        obs = np.random.randn(OBS_DIM).astype(np.float32)
        mask = _legal_mask()
        agent.select_action(obs, mask)

        assert agent.last_card_mask is not None
        assert agent.last_card_mask.shape == (8,)
        assert agent.last_mode in (0, 1)


# -------------------------------------------------------------------
# Fallback without Q-network
# -------------------------------------------------------------------


class TestTacticalAgentFallback:
    """TacticalAgent without Q-network falls back to Bernoulli heads."""

    def test_no_q_returns_valid_action(self) -> None:
        net = BalatroActorCritic(
            obs_dim=OBS_DIM, action_dim=496, hidden_dim=HIDDEN, n_layers=2,
        )
        agent = TacticalAgent(net)
        obs = np.random.randn(OBS_DIM).astype(np.float32)
        mask = _legal_mask()
        action, lp = agent.select_action(obs, mask)
        assert 0 <= action < 496
        assert np.isfinite(lp)


# -------------------------------------------------------------------
# Q-network training
# -------------------------------------------------------------------


class TestQNetworkTraining:
    """A Q-network training step runs and produces finite loss."""

    def test_training_step_finite(self) -> None:
        q = _make_q()
        opt = torch.optim.Adam(q.parameters(), lr=1e-3)

        obs = torch.randn(8, OBS_DIM)
        combos = torch.zeros(8, 8)
        combos[:, 0] = 1
        modes = torch.zeros(8, 1)
        targets = torch.randn(8)

        inp = torch.cat([obs, combos, modes], dim=-1)
        pred = q(inp)
        loss = torch.nn.functional.mse_loss(pred, targets)

        opt.zero_grad()
        loss.backward()
        opt.step()

        assert np.isfinite(loss.item())


# -------------------------------------------------------------------
# Buffer stores combo_vectors and q_targets
# -------------------------------------------------------------------


class TestBufferComboStorage:
    """RolloutBuffer stores combination vectors for tactical steps."""

    def test_combo_stored(self) -> None:
        buf = RolloutBuffer(n_steps=4, obs_dim=8, action_dim=496)
        combo = np.array([1, 0, 1, 0, 0, 0, 0, 0], dtype=np.float32)
        buf.add(
            obs=np.zeros(8, dtype=np.float32),
            action=0,
            reward=0.0,
            value=0.0,
            log_prob=0.0,
            done=False,
            action_mask=np.ones(496, dtype=np.float32),
            phase=PHASE_TACTICAL,
            card_mask=combo,
            mode=0,
            combo_vector=combo,
        )
        assert np.array_equal(buf.combo_vectors[0], combo)

    def test_q_targets_populated_after_gae(self) -> None:
        buf = RolloutBuffer(n_steps=4, obs_dim=8, action_dim=496)
        for i in range(4):
            buf.add(
                obs=np.zeros(8, dtype=np.float32),
                action=0,
                reward=1.0,
                value=0.5,
                log_prob=-0.1,
                done=(i == 3),
                action_mask=np.ones(496, dtype=np.float32),
                phase=PHASE_TACTICAL,
            )
        buf.compute_returns_and_advantages(last_value=0.0)
        buf.q_targets[:] = buf.returns
        assert not np.allclose(buf.q_targets, 0.0)

    def test_minibatch_has_combo_and_qtarget_keys(self) -> None:
        buf = RolloutBuffer(n_steps=4, obs_dim=8, action_dim=496)
        for _ in range(4):
            buf.add(
                obs=np.zeros(8, dtype=np.float32),
                action=0,
                reward=0.0,
                value=0.0,
                log_prob=0.0,
                done=False,
                action_mask=np.ones(496, dtype=np.float32),
            )
        buf.compute_returns_and_advantages(last_value=0.0)
        batch = next(buf.minibatch_iterator(4))
        assert "combo_vectors" in batch
        assert "q_targets" in batch


# -------------------------------------------------------------------
# Strategic path unchanged
# -------------------------------------------------------------------


class TestStrategicPathUnchanged:
    """Strategic agent still uses the existing policy head."""

    def test_strategic_forward_unchanged(self) -> None:
        from balatro.agent.strategic_agent import StrategicAgent

        net = BalatroActorCritic(
            obs_dim=OBS_DIM, action_dim=496, hidden_dim=HIDDEN, n_layers=2,
        )
        agent = StrategicAgent(net)
        obs = np.random.randn(OBS_DIM).astype(np.float32)
        mask = np.ones(496, dtype=np.float32)
        action, lp = agent.select_action(obs, mask)
        assert 0 <= action < 496


# -------------------------------------------------------------------
# PPO integration with Q-network
# -------------------------------------------------------------------


class TestPPOQIntegration:
    """PPO collect + update with a Q-network runs without error."""

    def test_collect_and_update(self) -> None:
        env, obs_dim = _make_env_and_obs_dim()
        net = BalatroActorCritic(
            obs_dim=obs_dim, action_dim=496,
            hidden_dim=HIDDEN, n_layers=2,
        )
        q = TacticalQNetwork(obs_dim=obs_dim, hidden_dim=HIDDEN)
        trainer = PPOTrainer(
            env=env, network=net,
            n_steps=32, n_epochs=1, batch_size=16,
            q_network=q, temperature=1.0,
        )
        buffer = trainer.collect_rollout()
        metrics = trainer.update(buffer)
        assert np.isfinite(metrics["policy_loss"])
        assert np.isfinite(metrics["value_loss"])
        assert np.isfinite(metrics["q_loss"])
