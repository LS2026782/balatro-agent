"""Training loop orchestration for the RL agent.

Manages both the Tactical and Strategic agents, coordinates rollout
collection, PPO updates, logging, and model checkpoint save/load.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from balatro.agent.buffers import RolloutBuffer
from balatro.agent.networks import BalatroActorCritic, TacticalQNetwork
from balatro.agent.ppo import PPOTrainer
from balatro.agent.strategic_agent import StrategicAgent
from balatro.agent.tactical_agent import TacticalAgent
from balatro.env.balatro_env import BalatroEnv
from balatro.env.wrappers import FlattenObservation

logger = logging.getLogger(__name__)


class TrainingOrchestrator:
    """Coordinates training of the Tactical and Strategic agents.

    Both agents share the same ``BalatroActorCritic`` backbone but use
    **independent policy/value head pairs** for their respective game
    phases (tactical heads for HAND, strategic heads for SHOP /
    BLIND_SELECT / PACK_OPEN).  The orchestrator:

    1. Wraps the environment with ``FlattenObservation``.
    2. Creates the network and PPO trainer.
    3. Runs interleaved rollout collection and PPO updates.
    4. Periodically saves model checkpoints.

    Parameters
    ----------
    env:
        Unwrapped ``BalatroEnv`` (will be wrapped automatically).
    hidden_dim:
        Width of hidden layers in the actor-critic network.
    lr:
        Learning rate for PPO.
    n_steps:
        Number of environment steps per rollout.
    total_timesteps:
        Total training budget in environment steps.
    checkpoint_dir:
        Directory for saving model checkpoints.
    checkpoint_interval:
        Save a checkpoint every *N* PPO iterations.
    use_q_network:
        If ``True``, create a ``TacticalQNetwork`` for combination
        evaluation in the HAND phase.
    q_temperature:
        Softmax temperature for Q-value exploration.
    use_scoring:
        If ``True``, use deterministic hand scoring for tactical
        decisions instead of the Q-network.
    """

    def __init__(
        self,
        env: BalatroEnv,
        *,
        hidden_dim: int = 512,
        lr: float = 3e-4,
        n_steps: int = 2048,
        total_timesteps: int = 10_000_000,
        checkpoint_dir: str = "checkpoints",
        checkpoint_interval: int = 50,
        use_q_network: bool = False,
        q_temperature: float = 1.0,
        use_scoring: bool = False,
    ) -> None:
        self.wrapped_env = FlattenObservation(env)

        obs_dim = int(np.prod(self.wrapped_env.observation_space.shape))
        action_dim = int(self.wrapped_env.action_space.n)

        self.network = BalatroActorCritic(
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
        )

        self.q_network: TacticalQNetwork | None = None
        if use_q_network:
            self.q_network = TacticalQNetwork(
                obs_dim=obs_dim, hidden_dim=hidden_dim,
            )

        self.tactical_agent = TacticalAgent(
            self.network,
            q_network=self.q_network,
            temperature=q_temperature,
            use_scoring=use_scoring,
        )
        self.strategic_agent = StrategicAgent(self.network)

        self.ppo = PPOTrainer(
            env=self.wrapped_env,
            network=self.network,
            lr=lr,
            n_steps=n_steps,
            total_timesteps=total_timesteps,
            q_network=self.q_network,
            temperature=q_temperature,
            use_scoring=use_scoring,
        )

        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_interval = checkpoint_interval
        self.total_timesteps = total_timesteps
        self.n_steps = n_steps
        self.use_scoring = use_scoring

        self._metrics_log: list[dict[str, float]] = []

    # -------------------------------------------------------------------
    # Training
    # -------------------------------------------------------------------

    def train(self) -> list[dict[str, float]]:
        """Run the full training loop, returning collected metrics."""
        timesteps = 0
        iteration = 0

        while timesteps < self.total_timesteps:
            buffer = self.ppo.collect_rollout()
            metrics = self.ppo.update(buffer)

            iteration += 1
            timesteps += self.n_steps
            metrics["iteration"] = float(iteration)
            metrics["timesteps"] = float(timesteps)
            self._metrics_log.append(metrics)

            logger.info(
                "iter=%d  steps=%d  policy_loss=%.4f  value_loss=%.4f  "
                "entropy=%.4f  lr=%.6f",
                iteration,
                timesteps,
                metrics["policy_loss"],
                metrics["value_loss"],
                metrics["entropy"],
                metrics["learning_rate"],
            )

            if iteration % self.checkpoint_interval == 0:
                self.save_checkpoint(
                    self.checkpoint_dir / f"checkpoint_{iteration}.pt",
                )

        self.save_checkpoint(self.checkpoint_dir / "checkpoint_final.pt")
        return self._metrics_log

    # -------------------------------------------------------------------
    # Checkpoint save / load
    # -------------------------------------------------------------------

    def save_checkpoint(self, path: str | Path) -> None:
        """Save the network weights and optimiser state."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data: dict[str, Any] = {
            "network_state_dict": self.network.state_dict(),
            "optimizer_state_dict": self.ppo.optimizer.state_dict(),
            "scheduler_state_dict": self.ppo.scheduler.state_dict(),
            "metrics": self._metrics_log,
        }
        if self.q_network is not None:
            data["q_network_state_dict"] = self.q_network.state_dict()
        if self.use_scoring:
            data["use_scoring"] = True
        torch.save(data, path)
        logger.info("Saved checkpoint to %s", path)

    def load_checkpoint(self, path: str | Path) -> None:
        """Load network weights and optimiser state from a checkpoint."""
        path = Path(path)
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        self.network.load_state_dict(checkpoint["network_state_dict"])
        self.ppo.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scheduler_state_dict" in checkpoint:
            self.ppo.scheduler.load_state_dict(
                checkpoint["scheduler_state_dict"],
            )
        if "q_network_state_dict" in checkpoint and self.q_network is not None:
            self.q_network.load_state_dict(
                checkpoint["q_network_state_dict"],
            )
        if "metrics" in checkpoint:
            self._metrics_log = checkpoint["metrics"]
        logger.info("Loaded checkpoint from %s", path)

    @property
    def metrics(self) -> list[dict[str, float]]:
        """Return the full training metrics log."""
        return list(self._metrics_log)
