"""Tests for TacticalQNetwork integration in training scripts (Sub-task 2)."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from balatro.agent.networks import BalatroActorCritic, TacticalQNetwork
from balatro.agent.trainer import TrainingOrchestrator
from balatro.engine.models import DeckType
from balatro.env.action_space import TOTAL_ACTIONS
from balatro.env.balatro_env import BalatroEnv
from balatro.env.wrappers import FlattenObservation

_HIDDEN = 32
_LAYERS = 2
_SCRIPT_DIR = str(Path(__file__).resolve().parent.parent)


def _obs_dim() -> int:
    env = FlattenObservation(BalatroEnv(seed=0))
    return int(np.prod(env.observation_space.shape))


# -------------------------------------------------------------------
# TrainingOrchestrator Q-network integration
# -------------------------------------------------------------------


class TestOrchestratorQNetwork:
    """Orchestrator creates and manages TacticalQNetwork."""

    def test_creates_q_network(self) -> None:
        env = BalatroEnv(seed=0)
        orch = TrainingOrchestrator(
            env, hidden_dim=_HIDDEN, n_steps=16, total_timesteps=16,
            use_q_network=True,
        )
        assert orch.q_network is not None
        assert isinstance(orch.q_network, TacticalQNetwork)

    def test_no_q_network_by_default_false(self) -> None:
        env = BalatroEnv(seed=0)
        orch = TrainingOrchestrator(
            env, hidden_dim=_HIDDEN, n_steps=16, total_timesteps=16,
            use_q_network=False,
        )
        assert orch.q_network is None

    def test_q_network_passed_to_ppo(self) -> None:
        env = BalatroEnv(seed=0)
        orch = TrainingOrchestrator(
            env, hidden_dim=_HIDDEN, n_steps=16, total_timesteps=16,
            use_q_network=True,
        )
        assert orch.ppo.q_network is orch.q_network

    def test_q_network_passed_to_tactical_agent(self) -> None:
        env = BalatroEnv(seed=0)
        orch = TrainingOrchestrator(
            env, hidden_dim=_HIDDEN, n_steps=16, total_timesteps=16,
            use_q_network=True,
        )
        assert orch.tactical_agent.q_network is orch.q_network


# -------------------------------------------------------------------
# Checkpoint save/load with Q-network
# -------------------------------------------------------------------


class TestCheckpointQNetwork:
    """Checkpoint includes and restores Q-network weights."""

    def test_save_includes_q_state(self, tmp_path: Path) -> None:
        env = BalatroEnv(seed=0)
        orch = TrainingOrchestrator(
            env, hidden_dim=_HIDDEN, n_steps=16, total_timesteps=16,
            use_q_network=True,
        )
        ckpt = tmp_path / "ckpt.pt"
        orch.save_checkpoint(ckpt)

        data = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        assert "q_network_state_dict" in data

    def test_save_without_q_omits_key(self, tmp_path: Path) -> None:
        env = BalatroEnv(seed=0)
        orch = TrainingOrchestrator(
            env, hidden_dim=_HIDDEN, n_steps=16, total_timesteps=16,
            use_q_network=False,
        )
        ckpt = tmp_path / "ckpt.pt"
        orch.save_checkpoint(ckpt)

        data = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        assert "q_network_state_dict" not in data

    def test_load_restores_q_weights(self, tmp_path: Path) -> None:
        env = BalatroEnv(seed=0)
        orch1 = TrainingOrchestrator(
            env, hidden_dim=_HIDDEN, n_steps=16, total_timesteps=16,
            use_q_network=True,
        )
        assert orch1.q_network is not None
        for p in orch1.q_network.parameters():
            p.data.fill_(0.42)

        ckpt = tmp_path / "ckpt.pt"
        orch1.save_checkpoint(ckpt)

        env2 = BalatroEnv(seed=0)
        orch2 = TrainingOrchestrator(
            env2, hidden_dim=_HIDDEN, n_steps=16, total_timesteps=16,
            use_q_network=True,
        )
        orch2.load_checkpoint(ckpt)

        assert orch2.q_network is not None
        for p in orch2.q_network.parameters():
            assert torch.allclose(p, torch.tensor(0.42))

    def test_load_without_q_key_graceful(self, tmp_path: Path) -> None:
        env = BalatroEnv(seed=0)
        orch_no_q = TrainingOrchestrator(
            env, hidden_dim=_HIDDEN, n_steps=16, total_timesteps=16,
            use_q_network=False,
        )
        ckpt = tmp_path / "ckpt.pt"
        orch_no_q.save_checkpoint(ckpt)

        env2 = BalatroEnv(seed=0)
        orch_with_q = TrainingOrchestrator(
            env2, hidden_dim=_HIDDEN, n_steps=16, total_timesteps=16,
            use_q_network=True,
        )
        orch_with_q.load_checkpoint(ckpt)


# -------------------------------------------------------------------
# CLI flags
# -------------------------------------------------------------------


class TestTrainCLIFlags:
    """train.py exposes the new CLI arguments."""

    def _help_text(self) -> str:
        result = subprocess.run(
            [sys.executable, "scripts/train.py", "--help"],
            capture_output=True, text=True,
            cwd=_SCRIPT_DIR,
        )
        return result.stdout

    def test_use_q_network_flag(self) -> None:
        assert "--use-q-network" in self._help_text()

    def test_q_temperature_flag(self) -> None:
        assert "--q-temperature" in self._help_text()

    def test_entropy_floor_default(self) -> None:
        text = self._help_text()
        assert "--entropy-floor" in text
        assert "0.001" in text

    def test_difficulty_threshold_default(self) -> None:
        assert "0.55" in self._help_text()

    def test_difficulty_increment_default(self) -> None:
        assert "0.05" in self._help_text()


# -------------------------------------------------------------------
# Evaluate and record_game Q-network loading
# -------------------------------------------------------------------


class TestEvaluateQLoading:
    """evaluate.py loads Q-network from checkpoint when present."""

    def test_loads_q_from_checkpoint(self, tmp_path: Path) -> None:
        from scripts.evaluate import TrainedAgent

        obs_dim = _obs_dim()
        net = BalatroActorCritic(obs_dim=obs_dim, action_dim=TOTAL_ACTIONS)
        q = TacticalQNetwork(obs_dim=obs_dim)

        ckpt = tmp_path / "ckpt.pt"
        torch.save({
            "network_state_dict": net.state_dict(),
            "q_network_state_dict": q.state_dict(),
        }, str(ckpt))

        agent = TrainedAgent(str(ckpt))
        assert agent.q_network is not None

    def test_no_q_key_falls_back(self, tmp_path: Path) -> None:
        from scripts.evaluate import TrainedAgent

        obs_dim = _obs_dim()
        net = BalatroActorCritic(obs_dim=obs_dim, action_dim=TOTAL_ACTIONS)

        ckpt = tmp_path / "ckpt.pt"
        torch.save({"network_state_dict": net.state_dict()}, str(ckpt))

        agent = TrainedAgent(str(ckpt))
        assert agent.q_network is None


class TestRecordGameQLoading:
    """record_game.py loads Q-network from checkpoint when present."""

    def test_loads_q_from_checkpoint(self, tmp_path: Path) -> None:
        from scripts.record_game import record_games

        obs_dim = _obs_dim()
        net = BalatroActorCritic(
            obs_dim=obs_dim, action_dim=TOTAL_ACTIONS,
            hidden_dim=_HIDDEN, n_layers=_LAYERS,
        )
        q = TacticalQNetwork(obs_dim=obs_dim, hidden_dim=_HIDDEN)

        ckpt = tmp_path / "ckpt.pt"
        torch.save({
            "network_state_dict": net.state_dict(),
            "q_network_state_dict": q.state_dict(),
        }, str(ckpt))

        out_dir = str(tmp_path / "replays")
        files = record_games(
            model_path=str(ckpt),
            deck="red",
            seed=42,
            n_games=1,
            output_dir=out_dir,
            hidden_dim=_HIDDEN,
            n_layers=_LAYERS,
        )
        assert len(files) == 1
        assert files[0].exists()
