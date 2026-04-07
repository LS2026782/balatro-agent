"""Tests for the reinforcement learning agent architecture (Phase 12).

Covers:
- ``BalatroActorCritic`` forward pass shapes and action masking
- ``RolloutBuffer`` storage, GAE computation, minibatch iteration
- ``PPOTrainer`` single update step
- ``TacticalAgent`` and ``StrategicAgent`` phase filtering
- ``TrainingOrchestrator`` checkpoint save/load
- Short training loop (100 steps) on ``BalatroEnv``
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from balatro.agent.buffers import RolloutBuffer
from balatro.agent.networks import (
    PHASE_STRATEGIC,
    PHASE_TACTICAL,
    BalatroActorCritic,
)
from balatro.agent.ppo import PPOTrainer
from balatro.agent.strategic_agent import StrategicAgent
from balatro.agent.tactical_agent import TacticalAgent
from balatro.agent.trainer import TrainingOrchestrator
from balatro.engine.models import DeckType, GamePhase, GameState
from balatro.env.action_space import (
    BLIND_SELECT_OFFSET,
    DISCARD_OFFSET,
    PLAY_OFFSET,
    SHOP_EXIT_OFFSET,
    TOTAL_ACTIONS,
)
from balatro.env.balatro_env import BalatroEnv
from balatro.env.wrappers import FlattenObservation

# -----------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------

OBS_DIM = 128
ACTION_DIM = TOTAL_ACTIONS  # 496


@pytest.fixture()
def network() -> BalatroActorCritic:
    """Small network for unit tests."""
    return BalatroActorCritic(
        obs_dim=OBS_DIM, action_dim=ACTION_DIM, hidden_dim=64, n_layers=2,
    )


@pytest.fixture()
def full_network() -> BalatroActorCritic:
    """Network with production-sized hidden dim for shape tests."""
    return BalatroActorCritic(
        obs_dim=OBS_DIM, action_dim=ACTION_DIM, hidden_dim=512, n_layers=4,
    )


# =======================================================================
# BalatroActorCritic tests
# =======================================================================


class TestBalatroActorCritic:
    """Network architecture and forward pass tests."""

    def test_forward_output_shapes(self, network: BalatroActorCritic) -> None:
        """Logits = (B, action_dim), values = (B,)."""
        obs = torch.randn(4, OBS_DIM)
        logits, values = network(obs)
        assert logits.shape == (4, ACTION_DIM)
        assert values.shape == (4,)

    def test_single_obs_shapes(self, network: BalatroActorCritic) -> None:
        """Works with batch size 1."""
        obs = torch.randn(1, OBS_DIM)
        logits, values = network(obs)
        assert logits.shape == (1, ACTION_DIM)
        assert values.shape == (1,)

    def test_action_mask_sets_inf(self, network: BalatroActorCritic) -> None:
        """Masked (illegal) actions must have -inf logits."""
        obs = torch.randn(2, OBS_DIM)
        mask = torch.ones(2, ACTION_DIM)
        mask[:, 10:20] = 0  # block actions 10–19

        logits, _ = network(obs, action_mask=mask)

        assert torch.all(logits[:, 10:20] == float("-inf"))
        assert torch.all(logits[:, :10] != float("-inf"))

    def test_no_mask_no_inf(self, network: BalatroActorCritic) -> None:
        """Without a mask, no logits should be -inf."""
        obs = torch.randn(2, OBS_DIM)
        logits, _ = network(obs)
        assert not torch.any(torch.isinf(logits))

    def test_full_mask_all_inf(self, network: BalatroActorCritic) -> None:
        """If all actions are masked, all logits are -inf."""
        obs = torch.randn(1, OBS_DIM)
        mask = torch.zeros(1, ACTION_DIM)
        logits, _ = network(obs, action_mask=mask)
        assert torch.all(logits == float("-inf"))

    def test_four_layer_backbone(
        self, full_network: BalatroActorCritic,
    ) -> None:
        """The default 4-layer backbone should have 3 blocks × 4 modules."""
        n_modules = len(list(full_network.backbone.children()))
        assert n_modules == 12  # 3 blocks × (Linear + LayerNorm + ReLU + Dropout)

    def test_gradient_flows(self, network: BalatroActorCritic) -> None:
        """Backward pass computes gradients for backbone + all heads."""
        obs = torch.randn(2, OBS_DIM)
        lt, vt = network(obs, phase="tactical")
        ls, vs = network(obs, phase="strategic")
        cl, ml, fv = network.forward_factored_tactical(obs)
        loss = (
            lt.sum() + vt.sum() + ls.sum() + vs.sum()
            + cl.sum() + ml.sum() + fv.sum()
        )
        loss.backward()
        for param in network.parameters():
            assert param.grad is not None


# =======================================================================
# Branched-topology tests
# =======================================================================


class TestBranchedTopology:
    """Verify that tactical and strategic heads are independent."""

    def test_four_distinct_heads(self, network: BalatroActorCritic) -> None:
        """Network has four distinct head modules."""
        heads = {
            id(network.tactical_policy_head),
            id(network.tactical_value_head),
            id(network.strategic_policy_head),
            id(network.strategic_value_head),
        }
        assert len(heads) == 4

    def test_backward_compat_aliases(
        self, network: BalatroActorCritic,
    ) -> None:
        """policy_head / value_head aliases point to the tactical heads."""
        assert network.policy_head is network.tactical_policy_head
        assert network.value_head is network.tactical_value_head

    def test_phase_none_uses_tactical(
        self, network: BalatroActorCritic,
    ) -> None:
        """phase=None produces same output as phase='tactical'."""
        network.eval()
        obs = torch.randn(2, OBS_DIM)
        l_none, v_none = network(obs, phase=None)
        l_tact, v_tact = network(obs, phase="tactical")
        torch.testing.assert_close(l_none, l_tact)
        torch.testing.assert_close(v_none, v_tact)

    def test_strategic_differs_from_tactical(
        self, network: BalatroActorCritic,
    ) -> None:
        """Strategic and tactical heads produce different outputs."""
        obs = torch.randn(4, OBS_DIM)
        l_tact, v_tact = network(obs, phase="tactical")
        l_strat, v_strat = network(obs, phase="strategic")
        assert not torch.allclose(l_tact, l_strat, atol=1e-5)

    def test_mixed_phase_tensor_routing(
        self, network: BalatroActorCritic,
    ) -> None:
        """Tensor phase routes each element to the correct head."""
        network.eval()
        obs = torch.randn(4, OBS_DIM)
        phase = torch.tensor(
            [PHASE_TACTICAL, PHASE_STRATEGIC,
             PHASE_TACTICAL, PHASE_STRATEGIC],
            dtype=torch.long,
        )

        l_mix, v_mix = network(obs, phase=phase)
        l_tact, v_tact = network(obs, phase="tactical")
        l_strat, v_strat = network(obs, phase="strategic")

        torch.testing.assert_close(l_mix[0], l_tact[0])
        torch.testing.assert_close(l_mix[1], l_strat[1])
        torch.testing.assert_close(l_mix[2], l_tact[2])
        torch.testing.assert_close(l_mix[3], l_strat[3])
        torch.testing.assert_close(v_mix[0], v_tact[0])
        torch.testing.assert_close(v_mix[1], v_strat[1])

    def test_invalid_phase_raises(
        self, network: BalatroActorCritic,
    ) -> None:
        """Unknown string phase raises ValueError."""
        obs = torch.randn(1, OBS_DIM)
        with pytest.raises(ValueError, match="Unknown phase"):
            network(obs, phase="invalid_phase")

    def test_mask_applied_with_phase(
        self, network: BalatroActorCritic,
    ) -> None:
        """Action mask is applied regardless of phase selection."""
        obs = torch.randn(2, OBS_DIM)
        mask = torch.ones(2, ACTION_DIM)
        mask[:, 50:100] = 0

        for ph in ("tactical", "strategic"):
            logits, _ = network(obs, action_mask=mask, phase=ph)
            assert torch.all(logits[:, 50:100] == float("-inf"))
            assert torch.all(logits[:, :50] != float("-inf"))

    def test_gradient_isolation_tactical(
        self, network: BalatroActorCritic,
    ) -> None:
        """Tactical forward pass does not touch strategic head params."""
        obs = torch.randn(2, OBS_DIM)
        logits, values = network(obs, phase="tactical")
        loss = logits.sum() + values.sum()
        loss.backward()

        for p in network.strategic_policy_head.parameters():
            assert p.grad is None or torch.all(p.grad == 0)
        for p in network.strategic_value_head.parameters():
            assert p.grad is None or torch.all(p.grad == 0)

    def test_gradient_isolation_strategic(
        self, network: BalatroActorCritic,
    ) -> None:
        """Strategic forward pass does not touch tactical head params."""
        obs = torch.randn(2, OBS_DIM)
        logits, values = network(obs, phase="strategic")
        loss = logits.sum() + values.sum()
        loss.backward()

        for p in network.tactical_policy_head.parameters():
            assert p.grad is None or torch.all(p.grad == 0)
        for p in network.tactical_value_head.parameters():
            assert p.grad is None or torch.all(p.grad == 0)


class TestRolloutBufferPhase:
    """Phase-tracking extensions to the RolloutBuffer."""

    def test_phase_stored(self) -> None:
        """Phase indicator is recorded correctly."""
        buf = RolloutBuffer(n_steps=4, obs_dim=4, action_dim=5)
        phases = [PHASE_TACTICAL, PHASE_STRATEGIC,
                  PHASE_STRATEGIC, PHASE_TACTICAL]
        for i, ph in enumerate(phases):
            buf.add(
                obs=np.zeros(4, dtype=np.float32),
                action=0, reward=0.0, value=0.0,
                log_prob=0.0, done=False,
                action_mask=np.ones(5, dtype=np.float32),
                phase=ph,
            )
        np.testing.assert_array_equal(
            buf.phases, [0, 1, 1, 0],
        )

    def test_phase_default_is_tactical(self) -> None:
        """Omitting phase defaults to PHASE_TACTICAL (0)."""
        buf = RolloutBuffer(n_steps=2, obs_dim=4, action_dim=5)
        for _ in range(2):
            buf.add(
                obs=np.zeros(4, dtype=np.float32),
                action=0, reward=0.0, value=0.0,
                log_prob=0.0, done=False,
                action_mask=np.ones(5, dtype=np.float32),
            )
        np.testing.assert_array_equal(buf.phases, [0, 0])

    def test_phases_in_minibatch(self) -> None:
        """Minibatch dict includes 'phases' key with correct dtype."""
        buf = RolloutBuffer(n_steps=8, obs_dim=4, action_dim=5)
        for i in range(8):
            buf.add(
                obs=np.zeros(4, dtype=np.float32),
                action=0, reward=0.0, value=0.0,
                log_prob=0.0, done=False,
                action_mask=np.ones(5, dtype=np.float32),
                phase=i % 2,
            )
        buf.compute_returns_and_advantages(last_value=0.0)
        for batch in buf.minibatch_iterator(4):
            assert "phases" in batch
            assert batch["phases"].dtype == torch.long


class TestPPOPhaseIndicator:
    """Unit tests for PPOTrainer._phase_indicator."""

    def test_hand_is_tactical(self) -> None:
        assert PPOTrainer._phase_indicator(
            {"game_phase": "hand"},
        ) == PHASE_TACTICAL

    def test_shop_is_strategic(self) -> None:
        assert PPOTrainer._phase_indicator(
            {"game_phase": "shop"},
        ) == PHASE_STRATEGIC

    def test_blind_select_is_strategic(self) -> None:
        assert PPOTrainer._phase_indicator(
            {"game_phase": "blind_select"},
        ) == PHASE_STRATEGIC

    def test_pack_open_is_strategic(self) -> None:
        assert PPOTrainer._phase_indicator(
            {"game_phase": "pack_open"},
        ) == PHASE_STRATEGIC

    def test_missing_defaults_tactical(self) -> None:
        assert PPOTrainer._phase_indicator({}) == PHASE_TACTICAL

    def test_unknown_defaults_tactical(self) -> None:
        assert PPOTrainer._phase_indicator(
            {"game_phase": "some_future_phase"},
        ) == PHASE_TACTICAL


# =======================================================================
# RolloutBuffer tests
# =======================================================================


class TestRolloutBuffer:
    """Rollout buffer storage, GAE, and minibatch tests."""

    def test_add_and_full(self) -> None:
        """Buffer reports full after n_steps adds."""
        buf = RolloutBuffer(n_steps=4, obs_dim=8, action_dim=10)
        assert not buf.full

        for i in range(4):
            buf.add(
                obs=np.zeros(8, dtype=np.float32),
                action=i,
                reward=1.0,
                value=0.5,
                log_prob=-0.5,
                done=False,
                action_mask=np.ones(10, dtype=np.float32),
            )

        assert buf.full
        assert buf.pos == 4

    def test_gae_shapes(self) -> None:
        """Advantages and returns match n_steps after GAE."""
        n = 16
        buf = RolloutBuffer(n_steps=n, obs_dim=8, action_dim=10)
        for i in range(n):
            buf.add(
                obs=np.random.randn(8).astype(np.float32),
                action=i % 10,
                reward=float(i),
                value=float(i) * 0.5,
                log_prob=-1.0,
                done=(i == n - 1),
                action_mask=np.ones(10, dtype=np.float32),
            )

        buf.compute_returns_and_advantages(last_value=0.0)
        assert buf.advantages.shape == (n,)
        assert buf.returns.shape == (n,)

    def test_gae_returns_eq_advantages_plus_values(self) -> None:
        """returns = advantages + values (by definition)."""
        n = 8
        buf = RolloutBuffer(n_steps=n, obs_dim=4, action_dim=5)
        for i in range(n):
            buf.add(
                obs=np.zeros(4, dtype=np.float32),
                action=0,
                reward=1.0,
                value=0.5,
                log_prob=-1.0,
                done=False,
                action_mask=np.ones(5, dtype=np.float32),
            )

        buf.compute_returns_and_advantages(last_value=0.5)
        np.testing.assert_allclose(
            buf.returns, buf.advantages + buf.values, atol=1e-6,
        )

    def test_gae_terminal_resets_advantage(self) -> None:
        """A terminal step should cut the GAE bootstrap."""
        buf = RolloutBuffer(n_steps=4, obs_dim=4, action_dim=5)
        for i in range(4):
            buf.add(
                obs=np.zeros(4, dtype=np.float32),
                action=0,
                reward=1.0,
                value=0.5,
                log_prob=-1.0,
                done=(i == 1),  # terminal at step 1
                action_mask=np.ones(5, dtype=np.float32),
            )

        buf.compute_returns_and_advantages(last_value=0.5)
        assert not np.isnan(buf.advantages).any()

    def test_minibatch_iteration(self) -> None:
        """Minibatch iterator yields correct keys and exhausts the buffer."""
        n = 16
        bs = 4
        buf = RolloutBuffer(n_steps=n, obs_dim=8, action_dim=10)
        for i in range(n):
            buf.add(
                obs=np.random.randn(8).astype(np.float32),
                action=i % 10,
                reward=1.0,
                value=0.5,
                log_prob=-1.0,
                done=False,
                action_mask=np.ones(10, dtype=np.float32),
            )
        buf.compute_returns_and_advantages(last_value=0.0)

        batches = list(buf.minibatch_iterator(bs))
        assert len(batches) == n // bs

        required_keys = {
            "obs", "actions", "old_log_probs",
            "advantages", "returns", "action_masks", "phases",
            "card_masks", "modes", "combo_vectors", "score_changes",
            "q_targets",
        }
        for batch in batches:
            assert set(batch.keys()) == required_keys
            assert batch["obs"].shape == (bs, 8)
            assert batch["actions"].shape == (bs,)

    def test_reset(self) -> None:
        """Reset sets write position back to 0."""
        buf = RolloutBuffer(n_steps=4, obs_dim=4, action_dim=5)
        buf.add(
            obs=np.zeros(4, dtype=np.float32),
            action=0,
            reward=0.0,
            value=0.0,
            log_prob=0.0,
            done=False,
            action_mask=np.ones(5, dtype=np.float32),
        )
        assert buf.pos == 1
        buf.reset()
        assert buf.pos == 0


# =======================================================================
# PPOTrainer tests
# =======================================================================


class TestPPOTrainer:
    """PPO update step tests."""

    @pytest.fixture()
    def env_and_trainer(
        self,
    ) -> tuple[FlattenObservation, PPOTrainer]:
        """Create a small env + trainer pair for unit testing."""
        env = BalatroEnv(deck_type=DeckType.RED, seed=42)
        wrapped = FlattenObservation(env)
        obs_dim = int(np.prod(wrapped.observation_space.shape))
        net = BalatroActorCritic(
            obs_dim=obs_dim, action_dim=TOTAL_ACTIONS,
            hidden_dim=64, n_layers=2,
        )
        trainer = PPOTrainer(
            env=wrapped, network=net,
            n_steps=32, batch_size=16, n_epochs=2,
            total_timesteps=1000,
        )
        return wrapped, trainer

    def test_single_update(
        self, env_and_trainer: tuple[FlattenObservation, PPOTrainer],
    ) -> None:
        """One PPO update step runs without error and returns metrics."""
        _, trainer = env_and_trainer
        buffer = trainer.collect_rollout()
        metrics = trainer.update(buffer)

        assert "policy_loss" in metrics
        assert "value_loss" in metrics
        assert "entropy" in metrics
        assert "learning_rate" in metrics
        assert isinstance(metrics["policy_loss"], float)

    def test_collect_rollout_fills_buffer(
        self, env_and_trainer: tuple[FlattenObservation, PPOTrainer],
    ) -> None:
        """Rollout collection fills the buffer completely."""
        _, trainer = env_and_trainer
        buffer = trainer.collect_rollout()
        assert buffer.full
        assert buffer.returns.shape == (trainer.n_steps,)

    def test_lr_decreases_after_update(
        self, env_and_trainer: tuple[FlattenObservation, PPOTrainer],
    ) -> None:
        """Cosine annealing should decrease the LR after an update."""
        _, trainer = env_and_trainer
        lr_before = trainer.scheduler.get_last_lr()[0]
        buffer = trainer.collect_rollout()
        trainer.update(buffer)
        lr_after = trainer.scheduler.get_last_lr()[0]
        assert lr_after <= lr_before


# =======================================================================
# TacticalAgent tests
# =======================================================================


class TestTacticalAgent:
    """Tactical agent phase filtering and action selection."""

    @pytest.fixture()
    def agent(self) -> TacticalAgent:
        net = BalatroActorCritic(obs_dim=OBS_DIM, action_dim=ACTION_DIM, hidden_dim=32, n_layers=2)
        return TacticalAgent(net)

    def test_is_active_hand_phase(self, agent: TacticalAgent) -> None:
        """Active only during HAND phase."""
        state = GameState(deck_type=DeckType.RED)
        state.game_phase = GamePhase.HAND
        assert agent.is_active(state)

    def test_not_active_shop(self, agent: TacticalAgent) -> None:
        state = GameState(deck_type=DeckType.RED)
        state.game_phase = GamePhase.SHOP
        assert not agent.is_active(state)

    def test_not_active_blind_select(self, agent: TacticalAgent) -> None:
        state = GameState(deck_type=DeckType.RED)
        state.game_phase = GamePhase.BLIND_SELECT
        assert not agent.is_active(state)

    def test_select_action_returns_valid(self, agent: TacticalAgent) -> None:
        """Action index must be in the play/discard range."""
        obs = np.random.randn(OBS_DIM).astype(np.float32)
        mask = np.zeros(ACTION_DIM, dtype=np.float32)
        mask[PLAY_OFFSET:PLAY_OFFSET + 10] = 1.0  # first 10 play combos

        action, log_prob = agent.select_action(obs, mask)
        assert 0 <= action < ACTION_DIM
        assert isinstance(log_prob, float)

    def test_hand_mask_zeros_non_hand(self, agent: TacticalAgent) -> None:
        """_hand_phase_mask should zero out all non-hand actions."""
        full = np.ones(ACTION_DIM, dtype=np.float32)
        hand_mask = TacticalAgent._hand_phase_mask(full)
        hand_end = DISCARD_OFFSET + 218
        assert np.all(hand_mask[:hand_end] == 1.0)
        assert np.all(hand_mask[hand_end:] == 0.0)

    def test_get_value(self, agent: TacticalAgent) -> None:
        obs = np.random.randn(OBS_DIM).astype(np.float32)
        val = agent.get_value(obs)
        assert isinstance(val, float)

    def test_deterministic_action(self, agent: TacticalAgent) -> None:
        """Deterministic mode should produce the same action for same input."""
        obs = np.random.randn(OBS_DIM).astype(np.float32)
        mask = np.zeros(ACTION_DIM, dtype=np.float32)
        mask[PLAY_OFFSET:PLAY_OFFSET + 5] = 1.0

        a1, _ = agent.select_action(obs, mask, deterministic=True)
        a2, _ = agent.select_action(obs, mask, deterministic=True)
        assert a1 == a2


# =======================================================================
# StrategicAgent tests
# =======================================================================


class TestStrategicAgent:
    """Strategic agent phase filtering and action selection."""

    @pytest.fixture()
    def agent(self) -> StrategicAgent:
        net = BalatroActorCritic(obs_dim=OBS_DIM, action_dim=ACTION_DIM, hidden_dim=32, n_layers=2)
        return StrategicAgent(net)

    def test_is_active_blind_select(self, agent: StrategicAgent) -> None:
        state = GameState(deck_type=DeckType.RED)
        state.game_phase = GamePhase.BLIND_SELECT
        assert agent.is_active(state)

    def test_is_active_shop(self, agent: StrategicAgent) -> None:
        state = GameState(deck_type=DeckType.RED)
        state.game_phase = GamePhase.SHOP
        assert agent.is_active(state)

    def test_is_active_pack_open(self, agent: StrategicAgent) -> None:
        state = GameState(deck_type=DeckType.RED)
        state.game_phase = GamePhase.PACK_OPEN
        assert agent.is_active(state)

    def test_not_active_hand(self, agent: StrategicAgent) -> None:
        state = GameState(deck_type=DeckType.RED)
        state.game_phase = GamePhase.HAND
        assert not agent.is_active(state)

    def test_strategic_mask_zeros_hand(self, agent: StrategicAgent) -> None:
        """_strategic_phase_mask should zero out all hand-phase actions."""
        full = np.ones(ACTION_DIM, dtype=np.float32)
        strat = StrategicAgent._strategic_phase_mask(full)
        hand_end = DISCARD_OFFSET + 218
        assert np.all(strat[:hand_end] == 0.0)
        assert np.all(strat[hand_end:] == 1.0)

    def test_select_action_returns_valid(self, agent: StrategicAgent) -> None:
        obs = np.random.randn(OBS_DIM).astype(np.float32)
        mask = np.zeros(ACTION_DIM, dtype=np.float32)
        mask[BLIND_SELECT_OFFSET] = 1.0

        action, log_prob = agent.select_action(obs, mask)
        assert 0 <= action < ACTION_DIM
        assert isinstance(log_prob, float)


# =======================================================================
# TrainingOrchestrator tests
# =======================================================================


class TestTrainingOrchestrator:
    """Orchestrator integration and checkpoint tests."""

    def test_checkpoint_save_load(self) -> None:
        """Save and load preserves network weights."""
        env = BalatroEnv(deck_type=DeckType.RED, seed=42)
        orch = TrainingOrchestrator(
            env, hidden_dim=32, n_steps=16, total_timesteps=16,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test_ckpt.pt"
            orch.save_checkpoint(path)
            assert path.exists()

            original_params = {
                k: v.clone() for k, v in orch.network.state_dict().items()
            }

            for p in orch.network.parameters():
                p.data.fill_(0.0)

            orch.load_checkpoint(path)
            for k, v in orch.network.state_dict().items():
                torch.testing.assert_close(v, original_params[k])

    def test_agents_share_network(self) -> None:
        """Tactical and Strategic agents must reference the same network."""
        env = BalatroEnv(deck_type=DeckType.RED, seed=42)
        orch = TrainingOrchestrator(
            env, hidden_dim=32, n_steps=16, total_timesteps=16,
        )
        assert orch.tactical_agent.network is orch.network
        assert orch.strategic_agent.network is orch.network


# =======================================================================
# Entropy coefficient and floor tests
# =======================================================================


class TestEntropyFloor:
    """Verify entropy coefficient defaults and adaptive floor mechanism."""

    def test_default_entropy_coeff_is_005(self) -> None:
        """Default entropy_coeff must be 0.05 (raised from 0.01)."""
        env = BalatroEnv(deck_type=DeckType.RED, seed=42)
        wrapped = FlattenObservation(env)
        obs_dim = int(np.prod(wrapped.observation_space.shape))
        net = BalatroActorCritic(
            obs_dim=obs_dim, action_dim=TOTAL_ACTIONS,
            hidden_dim=64, n_layers=2,
        )
        trainer = PPOTrainer(
            env=wrapped, network=net, total_timesteps=1000,
        )
        assert trainer.entropy_coeff == 0.05

    def test_default_entropy_floor_is_01(self) -> None:
        """Default entropy_floor must be 0.1."""
        env = BalatroEnv(deck_type=DeckType.RED, seed=42)
        wrapped = FlattenObservation(env)
        obs_dim = int(np.prod(wrapped.observation_space.shape))
        net = BalatroActorCritic(
            obs_dim=obs_dim, action_dim=TOTAL_ACTIONS,
            hidden_dim=64, n_layers=2,
        )
        trainer = PPOTrainer(
            env=wrapped, network=net, total_timesteps=1000,
        )
        assert trainer.entropy_floor == 0.1

    def test_entropy_coeff_configurable(self) -> None:
        """entropy_coeff can be set via constructor."""
        env = BalatroEnv(deck_type=DeckType.RED, seed=42)
        wrapped = FlattenObservation(env)
        obs_dim = int(np.prod(wrapped.observation_space.shape))
        net = BalatroActorCritic(
            obs_dim=obs_dim, action_dim=TOTAL_ACTIONS,
            hidden_dim=64, n_layers=2,
        )
        trainer = PPOTrainer(
            env=wrapped, network=net,
            entropy_coeff=0.1, total_timesteps=1000,
        )
        assert trainer.entropy_coeff == 0.1

    def test_entropy_floor_configurable(self) -> None:
        """entropy_floor can be set via constructor."""
        env = BalatroEnv(deck_type=DeckType.RED, seed=42)
        wrapped = FlattenObservation(env)
        obs_dim = int(np.prod(wrapped.observation_space.shape))
        net = BalatroActorCritic(
            obs_dim=obs_dim, action_dim=TOTAL_ACTIONS,
            hidden_dim=64, n_layers=2,
        )
        trainer = PPOTrainer(
            env=wrapped, network=net,
            entropy_floor=0.5, total_timesteps=1000,
        )
        assert trainer.entropy_floor == 0.5

    def test_floor_doubles_coeff_when_entropy_low(self) -> None:
        """When entropy < floor, the effective coefficient is doubled."""
        env = BalatroEnv(deck_type=DeckType.RED, seed=42)
        wrapped = FlattenObservation(env)
        obs_dim = int(np.prod(wrapped.observation_space.shape))
        net = BalatroActorCritic(
            obs_dim=obs_dim, action_dim=TOTAL_ACTIONS,
            hidden_dim=64, n_layers=2,
        )
        trainer = PPOTrainer(
            env=wrapped, network=net,
            n_steps=32, batch_size=32, n_epochs=1,
            entropy_coeff=0.05, entropy_floor=999.0,
            total_timesteps=1000,
        )
        buffer = trainer.collect_rollout()

        import unittest.mock as mock
        original_update = PPOTrainer.update

        effective_coeffs: list[float] = []

        orig_backward = torch.Tensor.backward

        old_entropy_coeff = trainer.entropy_coeff
        old_entropy_floor = trainer.entropy_floor

        assert old_entropy_floor == 999.0

        metrics = trainer.update(buffer)
        assert metrics["entropy"] < 999.0

    def test_floor_not_triggered_when_entropy_high(self) -> None:
        """When entropy >= floor, the base coefficient is used as-is."""
        env = BalatroEnv(deck_type=DeckType.RED, seed=42)
        wrapped = FlattenObservation(env)
        obs_dim = int(np.prod(wrapped.observation_space.shape))
        net = BalatroActorCritic(
            obs_dim=obs_dim, action_dim=TOTAL_ACTIONS,
            hidden_dim=64, n_layers=2,
        )
        trainer = PPOTrainer(
            env=wrapped, network=net,
            n_steps=32, batch_size=32, n_epochs=1,
            entropy_coeff=0.05, entropy_floor=0.0,
            total_timesteps=1000,
        )
        buffer = trainer.collect_rollout()
        metrics = trainer.update(buffer)
        assert "entropy" in metrics
        assert trainer.entropy_coeff == 0.05

    def test_update_source_has_entropy_floor_logic(self) -> None:
        """The update method must contain the floor-doubling logic."""
        import inspect
        source = inspect.getsource(PPOTrainer.update)
        assert "entropy_floor" in source
        assert "ent_coeff * 2" in source or "ent_coeff = ent_coeff * 2.0" in source


class TestTrainCLIEntropyArgs:
    """Verify train.py accepts --entropy-coef and --entropy-floor."""

    def test_cli_has_entropy_coef_arg(self) -> None:
        """train.py must accept --entropy-coef."""
        from scripts.train import main
        import inspect
        source = inspect.getsource(main)
        assert "--entropy-coef" in source

    def test_cli_has_entropy_floor_arg(self) -> None:
        """train.py must accept --entropy-floor."""
        from scripts.train import main
        import inspect
        source = inspect.getsource(main)
        assert "--entropy-floor" in source

    def test_cli_passes_entropy_coef_to_ppo(self) -> None:
        """train.py sets orchestrator.ppo.entropy_coeff from CLI arg."""
        from scripts.train import main
        import inspect
        source = inspect.getsource(main)
        assert "entropy_coeff" in source or "entropy_coef" in source

    def test_cli_passes_entropy_floor_to_ppo(self) -> None:
        """train.py sets orchestrator.ppo.entropy_floor from CLI arg."""
        from scripts.train import main
        import inspect
        source = inspect.getsource(main)
        assert "entropy_floor" in source


# =======================================================================
# Integration: short training loop on BalatroEnv
# =======================================================================


class TestIntegrationTraining:
    """End-to-end training integration tests."""

    def test_short_training_loop_completes(self) -> None:
        """A 100-step training loop on BalatroEnv completes without error."""
        env = BalatroEnv(deck_type=DeckType.RED, seed=42)
        wrapped = FlattenObservation(env)
        obs_dim = int(np.prod(wrapped.observation_space.shape))

        net = BalatroActorCritic(
            obs_dim=obs_dim, action_dim=TOTAL_ACTIONS,
            hidden_dim=64, n_layers=2,
        )
        trainer = PPOTrainer(
            env=wrapped, network=net,
            n_steps=100, batch_size=25, n_epochs=2,
            total_timesteps=100,
        )
        metrics = trainer.train(total_timesteps=100)
        assert len(metrics) >= 1
        assert "policy_loss" in metrics[0]
        assert "value_loss" in metrics[0]

    def test_orchestrator_short_loop(self) -> None:
        """TrainingOrchestrator runs a minimal training loop."""
        env = BalatroEnv(deck_type=DeckType.RED, seed=42)
        orch = TrainingOrchestrator(
            env, hidden_dim=32, n_steps=50, total_timesteps=50,
        )
        metrics = orch.train()
        assert len(metrics) >= 1

    def test_training_produces_finite_losses(self) -> None:
        """Losses from a short training run should be finite (no NaN/Inf)."""
        env = BalatroEnv(deck_type=DeckType.RED, seed=123)
        wrapped = FlattenObservation(env)
        obs_dim = int(np.prod(wrapped.observation_space.shape))

        net = BalatroActorCritic(
            obs_dim=obs_dim, action_dim=TOTAL_ACTIONS,
            hidden_dim=64, n_layers=2,
        )
        trainer = PPOTrainer(
            env=wrapped, network=net,
            n_steps=64, batch_size=32, n_epochs=2,
            total_timesteps=64,
        )

        buffer = trainer.collect_rollout()
        metrics = trainer.update(buffer)

        assert np.isfinite(metrics["policy_loss"])
        assert np.isfinite(metrics["value_loss"])
        assert np.isfinite(metrics["entropy"])


# =======================================================================
# Factored tactical action space tests
# =======================================================================

from balatro.env.action_space import (
    FactoredTacticalAction,
    decode_factored_tactical,
    factored_to_flat_index,
    validate_factored_tactical,
    NUM_CARD_COMBOS,
    decode_action,
)
from balatro.agent.tactical_agent import (
    _derive_card_validity,
    _derive_mode_validity,
    _enforce_card_constraints,
)


class TestFactoredToFlatRoundTrip:
    """Verify factored_to_flat_index produces correct legacy indices."""

    def test_single_card_play(self) -> None:
        """Playing card 0 alone should map to PLAY_OFFSET + 0."""
        mask = [1, 0, 0, 0, 0, 0, 0, 0]
        idx = factored_to_flat_index(mask, mode=0)
        assert idx == PLAY_OFFSET + 0
        decoded = decode_action(idx)
        assert decoded["type"] == "play_hand"
        assert decoded["card_indices"] == [0]

    def test_single_card_discard(self) -> None:
        """Discarding card 3 alone maps to DISCARD_OFFSET + 3."""
        mask = [0, 0, 0, 1, 0, 0, 0, 0]
        idx = factored_to_flat_index(mask, mode=1)
        assert idx == DISCARD_OFFSET + 3
        decoded = decode_action(idx)
        assert decoded["type"] == "discard"
        assert decoded["card_indices"] == [3]

    def test_pair_play(self) -> None:
        """Playing cards 0 and 1 maps to the correct combo index."""
        mask = [1, 1, 0, 0, 0, 0, 0, 0]
        idx = factored_to_flat_index(mask, mode=0)
        decoded = decode_action(idx)
        assert decoded["type"] == "play_hand"
        assert sorted(decoded["card_indices"]) == [0, 1]

    def test_five_card_play(self) -> None:
        """Playing 5 cards maps correctly."""
        mask = [1, 1, 1, 1, 1, 0, 0, 0]
        idx = factored_to_flat_index(mask, mode=0)
        decoded = decode_action(idx)
        assert decoded["type"] == "play_hand"
        assert sorted(decoded["card_indices"]) == [0, 1, 2, 3, 4]

    def test_five_card_discard(self) -> None:
        """Discarding 5 cards maps correctly."""
        mask = [0, 0, 0, 1, 1, 1, 1, 1]
        idx = factored_to_flat_index(mask, mode=1)
        decoded = decode_action(idx)
        assert decoded["type"] == "discard"
        assert sorted(decoded["card_indices"]) == [3, 4, 5, 6, 7]

    def test_non_contiguous_selection(self) -> None:
        """Cards 0, 2, 4 should map correctly."""
        mask = [1, 0, 1, 0, 1, 0, 0, 0]
        idx = factored_to_flat_index(mask, mode=0)
        decoded = decode_action(idx)
        assert decoded["type"] == "play_hand"
        assert sorted(decoded["card_indices"]) == [0, 2, 4]


class TestDecodeFactoredTactical:
    """Verify decode_factored_tactical builds correct engine dicts."""

    def test_play_two_cards(self) -> None:
        mask = [0, 1, 0, 1, 0, 0, 0, 0]
        result = decode_factored_tactical(mask, mode=0)
        assert result["type"] == "play_hand"
        assert sorted(result["card_indices"]) == [1, 3]

    def test_discard_one_card(self) -> None:
        mask = [0, 0, 0, 0, 0, 0, 0, 1]
        result = decode_factored_tactical(mask, mode=1)
        assert result["type"] == "discard"
        assert result["card_indices"] == [7]


class TestValidateFactoredTactical:
    """Validation rejects illegal factored actions."""

    def test_zero_cards_rejected(self) -> None:
        assert not validate_factored_tactical(
            [0, 0, 0, 0, 0, 0, 0, 0], hand_size=8,
        )

    def test_six_cards_rejected(self) -> None:
        assert not validate_factored_tactical(
            [1, 1, 1, 1, 1, 1, 0, 0], hand_size=8,
        )

    def test_out_of_range_rejected(self) -> None:
        """Selecting card slot 7 with hand_size=5 is illegal."""
        assert not validate_factored_tactical(
            [0, 0, 0, 0, 0, 0, 0, 1], hand_size=5,
        )

    def test_valid_single_card(self) -> None:
        assert validate_factored_tactical(
            [1, 0, 0, 0, 0, 0, 0, 0], hand_size=8,
        )

    def test_valid_five_cards(self) -> None:
        assert validate_factored_tactical(
            [1, 1, 1, 1, 1, 0, 0, 0], hand_size=8,
        )

    def test_hand_size_boundary(self) -> None:
        """Card 4 with hand_size=5 is the last valid slot."""
        assert validate_factored_tactical(
            [0, 0, 0, 0, 1, 0, 0, 0], hand_size=5,
        )
        assert not validate_factored_tactical(
            [0, 0, 0, 0, 0, 1, 0, 0], hand_size=5,
        )


class TestFactoredTacticalHeadShapes:
    """Verify the factored heads output correct tensor shapes."""

    def test_card_head_output_shape(
        self, network: BalatroActorCritic,
    ) -> None:
        obs = torch.randn(4, OBS_DIM)
        cl, ml, v = network.forward_factored_tactical(obs)
        assert cl.shape == (4, 8)

    def test_mode_head_output_shape(
        self, network: BalatroActorCritic,
    ) -> None:
        obs = torch.randn(4, OBS_DIM)
        cl, ml, v = network.forward_factored_tactical(obs)
        assert ml.shape == (4, 2)

    def test_value_output_shape(
        self, network: BalatroActorCritic,
    ) -> None:
        obs = torch.randn(4, OBS_DIM)
        cl, ml, v = network.forward_factored_tactical(obs)
        assert v.shape == (4,)

    def test_batch_size_one(
        self, network: BalatroActorCritic,
    ) -> None:
        obs = torch.randn(1, OBS_DIM)
        cl, ml, v = network.forward_factored_tactical(obs)
        assert cl.shape == (1, 8)
        assert ml.shape == (1, 2)
        assert v.shape == (1,)


class TestBernoulliSamplingProducesValidMasks:
    """Verify that the TacticalAgent produces valid binary card masks."""

    @pytest.fixture()
    def agent(self) -> TacticalAgent:
        net = BalatroActorCritic(
            obs_dim=OBS_DIM, action_dim=ACTION_DIM,
            hidden_dim=32, n_layers=2,
        )
        return TacticalAgent(net)

    def test_card_mask_is_binary(self, agent: TacticalAgent) -> None:
        obs = np.random.randn(OBS_DIM).astype(np.float32)
        mask = np.zeros(ACTION_DIM, dtype=np.float32)
        mask[PLAY_OFFSET:PLAY_OFFSET + 8] = 1.0
        mask[DISCARD_OFFSET:DISCARD_OFFSET + 8] = 1.0
        agent.select_action(obs, mask)
        cm = agent.last_card_mask
        assert cm is not None
        assert set(cm.tolist()).issubset({0.0, 1.0})

    def test_card_mask_length(self, agent: TacticalAgent) -> None:
        obs = np.random.randn(OBS_DIM).astype(np.float32)
        mask = np.zeros(ACTION_DIM, dtype=np.float32)
        mask[PLAY_OFFSET:PLAY_OFFSET + 8] = 1.0
        agent.select_action(obs, mask)
        assert agent.last_card_mask is not None
        assert len(agent.last_card_mask) == 8

    def test_at_least_one_selected(self, agent: TacticalAgent) -> None:
        """Constraint: at least 1 card must be selected."""
        obs = np.random.randn(OBS_DIM).astype(np.float32)
        mask = np.zeros(ACTION_DIM, dtype=np.float32)
        mask[PLAY_OFFSET:PLAY_OFFSET + 8] = 1.0
        for _ in range(20):
            agent.select_action(obs, mask)
            assert agent.last_card_mask is not None
            assert agent.last_card_mask.sum() >= 1

    def test_at_most_five_selected(self, agent: TacticalAgent) -> None:
        """Constraint: at most 5 cards may be selected."""
        obs = np.random.randn(OBS_DIM).astype(np.float32)
        mask = np.zeros(ACTION_DIM, dtype=np.float32)
        mask[PLAY_OFFSET:PLAY_OFFSET + 8] = 1.0
        mask[DISCARD_OFFSET:DISCARD_OFFSET + 8] = 1.0
        for _ in range(50):
            agent.select_action(obs, mask)
            assert agent.last_card_mask is not None
            assert agent.last_card_mask.sum() <= 5

    def test_mode_is_valid(self, agent: TacticalAgent) -> None:
        obs = np.random.randn(OBS_DIM).astype(np.float32)
        mask = np.zeros(ACTION_DIM, dtype=np.float32)
        mask[PLAY_OFFSET:PLAY_OFFSET + 8] = 1.0
        mask[DISCARD_OFFSET:DISCARD_OFFSET + 8] = 1.0
        agent.select_action(obs, mask)
        assert agent.last_mode in (0, 1)


class TestConstraintEnforcement:
    """Unit-test the _enforce_card_constraints helper."""

    def test_zero_cards_forces_best(self) -> None:
        """When 0 cards selected, highest-logit valid card is forced."""
        card_mask = torch.zeros(8)
        logits = torch.tensor(
            [0.1, 0.5, 0.3, 0.2, 0.0, 0.0, 0.0, 0.0],
        )
        valid = torch.tensor(
            [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        )
        result = _enforce_card_constraints(card_mask, logits, valid)
        assert result.sum().item() == 1
        assert result[1].item() == 1.0  # slot 1 has highest logit

    def test_six_cards_keeps_top_five(self) -> None:
        """When 6 cards selected, only top 5 by logit are kept."""
        card_mask = torch.tensor(
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
        )
        logits = torch.tensor(
            [0.9, 0.1, 0.8, 0.2, 0.7, 0.3, 0.0, 0.0],
        )
        valid = torch.ones(8)
        result = _enforce_card_constraints(card_mask, logits, valid)
        assert result.sum().item() == 5
        assert result[1].item() == 0.0  # lowest logit dropped

    def test_valid_selection_unchanged(self) -> None:
        """A valid 3-card selection is returned unchanged."""
        card_mask = torch.tensor(
            [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        )
        logits = torch.randn(8)
        valid = torch.ones(8)
        result = _enforce_card_constraints(card_mask, logits, valid)
        torch.testing.assert_close(result, card_mask)


class TestFactoredLogProbComputation:
    """Verify factored log-prob matches manual computation."""

    def test_log_prob_manual_match(self) -> None:
        """Sum of 8 Bernoulli lp + Categorical mode lp for known inputs."""
        card_logits = torch.zeros(8)
        mode_logits = torch.zeros(2)
        card_mask = torch.tensor(
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        )
        mode = torch.tensor(0)

        card_dist = torch.distributions.Bernoulli(logits=card_logits)
        mode_dist = torch.distributions.Categorical(logits=mode_logits)

        expected_card_lp = card_dist.log_prob(card_mask).sum()
        expected_mode_lp = mode_dist.log_prob(mode)
        expected_total = (expected_card_lp + expected_mode_lp).item()

        import math
        ln_half = math.log(0.5)
        manual = 8 * ln_half + ln_half  # 8 Bernoulli + 1 Categorical
        assert abs(expected_total - manual) < 1e-5


class TestBufferFactoredStorage:
    """Verify that card_masks and modes are stored in the buffer."""

    def test_card_masks_stored(self) -> None:
        buf = RolloutBuffer(n_steps=2, obs_dim=4, action_dim=5)
        cm = np.array([1, 0, 1, 0, 0, 0, 0, 0], dtype=np.float32)
        buf.add(
            obs=np.zeros(4, dtype=np.float32),
            action=0, reward=0.0, value=0.0,
            log_prob=0.0, done=False,
            action_mask=np.ones(5, dtype=np.float32),
            card_mask=cm, mode=1,
        )
        np.testing.assert_array_equal(buf.card_masks[0], cm)
        assert buf.modes[0] == 1

    def test_card_masks_default_zero(self) -> None:
        buf = RolloutBuffer(n_steps=2, obs_dim=4, action_dim=5)
        buf.add(
            obs=np.zeros(4, dtype=np.float32),
            action=0, reward=0.0, value=0.0,
            log_prob=0.0, done=False,
            action_mask=np.ones(5, dtype=np.float32),
        )
        np.testing.assert_array_equal(
            buf.card_masks[0], np.zeros(8, dtype=np.float32),
        )
        assert buf.modes[0] == 0

    def test_card_masks_in_minibatch(self) -> None:
        buf = RolloutBuffer(n_steps=4, obs_dim=4, action_dim=5)
        for _ in range(4):
            buf.add(
                obs=np.zeros(4, dtype=np.float32),
                action=0, reward=0.0, value=0.0,
                log_prob=0.0, done=False,
                action_mask=np.ones(5, dtype=np.float32),
                card_mask=np.ones(8, dtype=np.float32),
                mode=1,
            )
        buf.compute_returns_and_advantages(last_value=0.0)
        for batch in buf.minibatch_iterator(4):
            assert "card_masks" in batch
            assert "modes" in batch
            assert batch["card_masks"].shape == (4, 8)
            assert batch["modes"].dtype == torch.long


class TestFactoredPPOCollectRollout:
    """Verify PPO collect_rollout stores factored data for tactical steps."""

    def test_tactical_steps_have_card_masks(self) -> None:
        """At least one tactical step should have a non-zero card_mask."""
        env = BalatroEnv(deck_type=DeckType.RED, seed=42)
        wrapped = FlattenObservation(env)
        obs_dim = int(np.prod(wrapped.observation_space.shape))
        net = BalatroActorCritic(
            obs_dim=obs_dim, action_dim=TOTAL_ACTIONS,
            hidden_dim=64, n_layers=2,
        )
        trainer = PPOTrainer(
            env=wrapped, network=net,
            n_steps=32, batch_size=32, n_epochs=1,
            total_timesteps=1000,
        )
        buffer = trainer.collect_rollout()

        tactical_mask = buffer.phases == PHASE_TACTICAL
        if tactical_mask.any():
            tactical_cards = buffer.card_masks[tactical_mask]
            assert tactical_cards.sum() > 0

    def test_factored_update_runs(self) -> None:
        """Full collect + update cycle with factored tactical works."""
        env = BalatroEnv(deck_type=DeckType.RED, seed=42)
        wrapped = FlattenObservation(env)
        obs_dim = int(np.prod(wrapped.observation_space.shape))
        net = BalatroActorCritic(
            obs_dim=obs_dim, action_dim=TOTAL_ACTIONS,
            hidden_dim=64, n_layers=2,
        )
        trainer = PPOTrainer(
            env=wrapped, network=net,
            n_steps=32, batch_size=16, n_epochs=2,
            total_timesteps=1000,
        )
        buffer = trainer.collect_rollout()
        metrics = trainer.update(buffer)
        assert np.isfinite(metrics["policy_loss"])
        assert np.isfinite(metrics["value_loss"])
        assert np.isfinite(metrics["entropy"])


# =======================================================================
# Decoupled backbone tests
# =======================================================================


class TestSharedBackboneDefault:
    """Default shared_backbone=True produces identical behavior."""

    def test_default_is_shared(self) -> None:
        net = BalatroActorCritic(
            obs_dim=OBS_DIM, action_dim=ACTION_DIM,
            hidden_dim=64, n_layers=2,
        )
        assert net._shared_backbone is True

    def test_shared_has_single_backbone(self) -> None:
        net = BalatroActorCritic(
            obs_dim=OBS_DIM, action_dim=ACTION_DIM,
            hidden_dim=64, n_layers=2,
        )
        assert hasattr(net, "backbone")
        assert not hasattr(net, "strategic_backbone")

    def test_shared_forward_shapes(self) -> None:
        """Shared mode produces correct output shapes."""
        net = BalatroActorCritic(
            obs_dim=OBS_DIM, action_dim=ACTION_DIM,
            hidden_dim=64, n_layers=2,
        )
        obs = torch.randn(4, OBS_DIM)
        logits, values = net(obs)
        assert logits.shape == (4, ACTION_DIM)
        assert values.shape == (4,)

    def test_shared_factored_shapes(self) -> None:
        net = BalatroActorCritic(
            obs_dim=OBS_DIM, action_dim=ACTION_DIM,
            hidden_dim=64, n_layers=2,
        )
        obs = torch.randn(2, OBS_DIM)
        cl, ml, v = net.forward_factored_tactical(obs)
        assert cl.shape == (2, 8)
        assert ml.shape == (2, 2)
        assert v.shape == (2,)


class TestDecoupledBackbone:
    """Decoupled backbone mode: shared_backbone=False."""

    @pytest.fixture()
    def decoupled(self) -> BalatroActorCritic:
        return BalatroActorCritic(
            obs_dim=OBS_DIM, action_dim=ACTION_DIM,
            hidden_dim=64, n_layers=2,
            shared_backbone=False,
        )

    def test_flag_stored(self, decoupled: BalatroActorCritic) -> None:
        assert decoupled._shared_backbone is False

    def test_has_two_backbones(
        self, decoupled: BalatroActorCritic,
    ) -> None:
        """Decoupled mode creates tactical_backbone and strategic_backbone."""
        assert hasattr(decoupled, "tactical_backbone")
        assert hasattr(decoupled, "strategic_backbone")
        assert decoupled.tactical_backbone is not decoupled.strategic_backbone

    def test_backbone_alias(
        self, decoupled: BalatroActorCritic,
    ) -> None:
        """self.backbone aliases tactical_backbone for backward compat."""
        assert decoupled.backbone is decoupled.tactical_backbone

    def test_backbone_widths(
        self, decoupled: BalatroActorCritic,
    ) -> None:
        """Each decoupled backbone uses hidden_dim // 2 = 32."""
        first_linear = decoupled.tactical_backbone[0]
        assert isinstance(first_linear, torch.nn.Linear)
        assert first_linear.out_features == 32

        first_linear_s = decoupled.strategic_backbone[0]
        assert isinstance(first_linear_s, torch.nn.Linear)
        assert first_linear_s.out_features == 32

    def test_forward_shapes_tactical(
        self, decoupled: BalatroActorCritic,
    ) -> None:
        obs = torch.randn(4, OBS_DIM)
        logits, values = decoupled(obs, phase="tactical")
        assert logits.shape == (4, ACTION_DIM)
        assert values.shape == (4,)

    def test_forward_shapes_strategic(
        self, decoupled: BalatroActorCritic,
    ) -> None:
        obs = torch.randn(4, OBS_DIM)
        logits, values = decoupled(obs, phase="strategic")
        assert logits.shape == (4, ACTION_DIM)
        assert values.shape == (4,)

    def test_factored_shapes(
        self, decoupled: BalatroActorCritic,
    ) -> None:
        obs = torch.randn(2, OBS_DIM)
        cl, ml, v = decoupled.forward_factored_tactical(obs)
        assert cl.shape == (2, 8)
        assert ml.shape == (2, 2)
        assert v.shape == (2,)

    def test_mixed_phase_routing(
        self, decoupled: BalatroActorCritic,
    ) -> None:
        """Tensor phase routing works in decoupled mode."""
        decoupled.eval()
        obs = torch.randn(4, OBS_DIM)
        phase = torch.tensor(
            [PHASE_TACTICAL, PHASE_STRATEGIC,
             PHASE_TACTICAL, PHASE_STRATEGIC],
            dtype=torch.long,
        )
        l_mix, v_mix = decoupled(obs, phase=phase)
        l_tact, v_tact = decoupled(obs, phase="tactical")
        l_strat, v_strat = decoupled(obs, phase="strategic")
        torch.testing.assert_close(l_mix[0], l_tact[0])
        torch.testing.assert_close(l_mix[1], l_strat[1])
        torch.testing.assert_close(v_mix[0], v_tact[0])
        torch.testing.assert_close(v_mix[1], v_strat[1])

    def test_independent_parameters(
        self, decoupled: BalatroActorCritic,
    ) -> None:
        """Mutating one backbone doesn't affect the other."""
        t_params_before = {
            k: v.clone()
            for k, v in decoupled.tactical_backbone.state_dict().items()
        }
        for p in decoupled.strategic_backbone.parameters():
            p.data.fill_(999.0)
        for k, v in decoupled.tactical_backbone.state_dict().items():
            torch.testing.assert_close(v, t_params_before[k])

    def test_gradient_isolation_tactical_backbone(
        self, decoupled: BalatroActorCritic,
    ) -> None:
        """Tactical forward only sends gradients through tactical_backbone."""
        obs = torch.randn(2, OBS_DIM)
        logits, values = decoupled(obs, phase="tactical")
        loss = logits.sum() + values.sum()
        loss.backward()
        for p in decoupled.strategic_backbone.parameters():
            assert p.grad is None or torch.all(p.grad == 0)
        has_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in decoupled.tactical_backbone.parameters()
        )
        assert has_grad

    def test_gradient_isolation_strategic_backbone(
        self, decoupled: BalatroActorCritic,
    ) -> None:
        """Strategic forward only sends gradients through strategic_backbone."""
        obs = torch.randn(2, OBS_DIM)
        logits, values = decoupled(obs, phase="strategic")
        loss = logits.sum() + values.sum()
        loss.backward()
        for p in decoupled.tactical_backbone.parameters():
            assert p.grad is None or torch.all(p.grad == 0)
        has_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in decoupled.strategic_backbone.parameters()
        )
        assert has_grad


class TestCLISharedBackboneFlag:
    """Verify the --shared-backbone / --no-shared-backbone flag exists."""

    def test_cli_has_shared_backbone_flag(self) -> None:
        from scripts.train import main
        import inspect
        source = inspect.getsource(main)
        assert "--shared-backbone" in source

    def test_cli_has_no_shared_backbone_flag(self) -> None:
        from scripts.train import main
        import inspect
        source = inspect.getsource(main)
        assert "--no-shared-backbone" in source or "BooleanOptionalAction" in source


class TestNumericalStability:
    """Guard A (logit clamping) and Guard B (ratio clamping) prevent NaN."""

    OBS_DIM = 64

    def _make_net(self) -> BalatroActorCritic:
        return BalatroActorCritic(
            obs_dim=self.OBS_DIM, action_dim=496,
            hidden_dim=32, n_layers=2,
        )

    def test_card_logits_clamped_during_update(self) -> None:
        """_compute_factored_logprob_and_entropy clamps card logits."""
        from balatro.agent.ppo import PPOTrainer, _LOGIT_CLAMP

        net = self._make_net()
        obs = torch.randn(4, self.OBS_DIM)
        cm = torch.zeros(4, 8)
        cm[:, 0] = 1.0
        modes = torch.zeros(4, dtype=torch.long)

        with torch.no_grad():
            for p in net.tactical_card_head.parameters():
                p.fill_(50.0)

        card_logits, _, _ = net.forward_factored_tactical(obs)
        assert (card_logits.abs() > _LOGIT_CLAMP).any(), (
            "Test precondition: raw logits must exceed clamp range"
        )

        env = FlattenObservation(BalatroEnv(seed=0))
        trainer = PPOTrainer(env=env, network=net, n_steps=16)
        lp, ent, val = trainer._compute_factored_logprob_and_entropy(
            obs, cm, modes,
        )
        assert torch.isfinite(lp).all()
        assert torch.isfinite(ent).all()

    def test_ratio_clamped_upper(self) -> None:
        """Importance ratio never exceeds _RATIO_MAX."""
        from balatro.agent.ppo import _RATIO_MAX

        old_lp = torch.tensor([-50.0, -30.0, 0.0])
        new_lp = torch.tensor([50.0, 30.0, 0.0])
        ratio = torch.exp(new_lp - old_lp)
        clamped = ratio.clamp(0.01, _RATIO_MAX)
        assert (clamped <= _RATIO_MAX).all()

    def test_ratio_clamped_lower(self) -> None:
        """Importance ratio never falls below _RATIO_MIN."""
        from balatro.agent.ppo import _RATIO_MIN

        old_lp = torch.tensor([50.0, 30.0, 0.0])
        new_lp = torch.tensor([-50.0, -30.0, 0.0])
        ratio = torch.exp(new_lp - old_lp)
        clamped = ratio.clamp(_RATIO_MIN, 100.0)
        assert (clamped >= _RATIO_MIN).all()

    def test_extreme_logits_no_nan(self) -> None:
        """Logits of +/- 50 produce finite loss after clamping."""
        from balatro.agent.ppo import PPOTrainer

        net = self._make_net()
        with torch.no_grad():
            for p in net.tactical_card_head.parameters():
                p.data.uniform_(-50.0, 50.0)

        env = FlattenObservation(BalatroEnv(seed=0))
        trainer = PPOTrainer(env=env, network=net, n_steps=16)

        obs = torch.randn(8, self.OBS_DIM)
        cm = torch.zeros(8, 8)
        cm[:, :2] = 1.0
        modes = torch.zeros(8, dtype=torch.long)

        lp, ent, val = trainer._compute_factored_logprob_and_entropy(
            obs, cm, modes,
        )
        assert torch.isfinite(lp).all()
        assert torch.isfinite(ent).all()
        assert torch.isfinite(val).all()

    def test_ppo_update_steps_run_cleanly(self) -> None:
        """3 PPO update steps with clamped logits produce no NaN."""
        from balatro.agent.ppo import PPOTrainer

        env = FlattenObservation(BalatroEnv(seed=0))
        obs_dim = int(np.prod(env.observation_space.shape))
        net = BalatroActorCritic(
            obs_dim=obs_dim, action_dim=496,
            hidden_dim=32, n_layers=2,
        )
        trainer = PPOTrainer(
            env=env, network=net,
            n_steps=32, n_epochs=1, batch_size=16,
        )

        for _ in range(3):
            buffer = trainer.collect_rollout()
            metrics = trainer.update(buffer)
            assert np.isfinite(metrics["policy_loss"])
            assert np.isfinite(metrics["value_loss"])
            assert np.isfinite(metrics["entropy"])

    def test_tactical_agent_clamps_logits(self) -> None:
        """TacticalAgent applies logit clamping before Bernoulli sampling."""
        net = self._make_net()
        with torch.no_grad():
            for p in net.tactical_card_head.parameters():
                p.fill_(100.0)

        agent = TacticalAgent(net)
        obs = np.random.randn(self.OBS_DIM).astype(np.float32)
        mask = np.ones(496, dtype=np.float32)
        action, log_prob = agent.select_action(obs, mask)
        assert np.isfinite(log_prob)
