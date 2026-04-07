"""Rollout buffer for on-policy experience collection.

Stores transitions from environment interaction and computes Generalised
Advantage Estimation (GAE) for PPO updates.  Also provides a lightweight
``CounterfactualBuffer`` for hypothetical hand-scoring examples used to
accelerate Q-network learning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Generator

import numpy as np
import torch


@dataclass
class RolloutBuffer:
    """Fixed-size buffer for a single rollout of ``n_steps`` transitions.

    After :meth:`compute_returns_and_advantages`, the ``advantages`` and
    ``returns`` arrays are populated and ready for minibatch iteration.
    """

    n_steps: int
    obs_dim: int
    action_dim: int

    observations: np.ndarray = field(init=False)
    actions: np.ndarray = field(init=False)
    rewards: np.ndarray = field(init=False)
    values: np.ndarray = field(init=False)
    log_probs: np.ndarray = field(init=False)
    dones: np.ndarray = field(init=False)
    action_masks: np.ndarray = field(init=False)
    phases: np.ndarray = field(init=False)
    card_masks: np.ndarray = field(init=False)
    modes: np.ndarray = field(init=False)
    combo_vectors: np.ndarray = field(init=False)
    score_changes: np.ndarray = field(init=False)
    wins: np.ndarray = field(init=False)
    q_targets: np.ndarray = field(init=False)

    advantages: np.ndarray = field(init=False)
    returns: np.ndarray = field(init=False)

    pos: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        self.observations = np.zeros(
            (self.n_steps, self.obs_dim), dtype=np.float32,
        )
        self.actions = np.zeros(self.n_steps, dtype=np.int64)
        self.rewards = np.zeros(self.n_steps, dtype=np.float32)
        self.values = np.zeros(self.n_steps, dtype=np.float32)
        self.log_probs = np.zeros(self.n_steps, dtype=np.float32)
        self.dones = np.zeros(self.n_steps, dtype=np.float32)
        self.action_masks = np.ones(
            (self.n_steps, self.action_dim), dtype=np.float32,
        )
        self.phases = np.zeros(self.n_steps, dtype=np.int8)
        self.card_masks = np.zeros(
            (self.n_steps, 8), dtype=np.float32,
        )
        self.modes = np.zeros(self.n_steps, dtype=np.int64)
        self.combo_vectors = np.zeros(
            (self.n_steps, 8), dtype=np.float32,
        )
        self.score_changes = np.zeros(self.n_steps, dtype=np.float32)
        self.wins = np.zeros(self.n_steps, dtype=np.bool_)
        self.q_targets = np.zeros(self.n_steps, dtype=np.float32)
        self.advantages = np.zeros(self.n_steps, dtype=np.float32)
        self.returns = np.zeros(self.n_steps, dtype=np.float32)

    def add(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        value: float,
        log_prob: float,
        done: bool,
        action_mask: np.ndarray,
        phase: int = 0,
        card_mask: np.ndarray | None = None,
        mode: int = 0,
        combo_vector: np.ndarray | None = None,
        score_change: float = 0.0,
        won: bool = False,
    ) -> None:
        """Store a single transition at the current write position.

        Parameters
        ----------
        phase:
            Head-routing indicator (0 = tactical, 1 = strategic).
            See ``balatro.agent.networks.PHASE_TACTICAL`` /
            ``PHASE_STRATEGIC``.
        card_mask:
            Factored card selection (8 floats, 0/1). Only meaningful
            for tactical (HAND) phases.
        mode:
            Play (0) or discard (1). Only meaningful for tactical phases.
        combo_vector:
            8-element binary card-selection vector for Q-network
            training.  Only meaningful for tactical phases.
        score_change:
            Raw chip score from the hand just played.  Used to build
            hand-quality-aware Q-targets.  0.0 for non-HAND steps.
        won:
            Whether this terminal step is a game win.
        """
        self.observations[self.pos] = obs
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.values[self.pos] = value
        self.log_probs[self.pos] = log_prob
        self.dones[self.pos] = float(done)
        self.action_masks[self.pos] = action_mask.astype(np.float32)
        self.phases[self.pos] = phase
        if card_mask is not None:
            self.card_masks[self.pos] = card_mask.astype(np.float32)
        self.modes[self.pos] = mode
        if combo_vector is not None:
            self.combo_vectors[self.pos] = combo_vector.astype(np.float32)
        self.score_changes[self.pos] = score_change
        self.wins[self.pos] = won
        self.pos += 1

    @property
    def full(self) -> bool:
        """Return ``True`` when ``n_steps`` transitions have been added."""
        return self.pos >= self.n_steps

    def compute_returns_and_advantages(
        self,
        last_value: float,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> None:
        """Compute GAE advantages and discounted returns in-place.

        Parameters
        ----------
        last_value:
            Bootstrapped value estimate for the state *after* the last
            stored transition (V(s_{T+1})).
        gamma:
            Discount factor.
        gae_lambda:
            GAE lambda for bias-variance trade-off.
        """
        last_gae = 0.0
        for t in reversed(range(self.n_steps)):
            if t == self.n_steps - 1:
                next_non_terminal = 1.0 - self.dones[t]
                next_value = last_value
            else:
                next_non_terminal = 1.0 - self.dones[t]
                next_value = self.values[t + 1]

            delta = (
                self.rewards[t]
                + gamma * next_value * next_non_terminal
                - self.values[t]
            )
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            self.advantages[t] = last_gae

        self.returns = self.advantages + self.values

    def minibatch_iterator(
        self,
        batch_size: int,
    ) -> Generator[dict[str, torch.Tensor], None, None]:
        """Yield shuffled minibatches as GPU-ready tensors.

        Each yielded dict contains keys: ``obs``, ``actions``,
        ``old_log_probs``, ``advantages``, ``returns``,
        ``action_masks``, and ``phases``.
        """
        indices = np.arange(self.n_steps)
        np.random.shuffle(indices)

        for start in range(0, self.n_steps, batch_size):
            end = start + batch_size
            batch_idx = indices[start:end]
            yield {
                "obs": torch.as_tensor(
                    self.observations[batch_idx], dtype=torch.float32,
                ),
                "actions": torch.as_tensor(
                    self.actions[batch_idx], dtype=torch.long,
                ),
                "old_log_probs": torch.as_tensor(
                    self.log_probs[batch_idx], dtype=torch.float32,
                ),
                "advantages": torch.as_tensor(
                    self.advantages[batch_idx], dtype=torch.float32,
                ),
                "returns": torch.as_tensor(
                    self.returns[batch_idx], dtype=torch.float32,
                ),
                "action_masks": torch.as_tensor(
                    self.action_masks[batch_idx], dtype=torch.float32,
                ),
                "phases": torch.as_tensor(
                    self.phases[batch_idx], dtype=torch.long,
                ),
                "card_masks": torch.as_tensor(
                    self.card_masks[batch_idx], dtype=torch.float32,
                ),
                "modes": torch.as_tensor(
                    self.modes[batch_idx], dtype=torch.long,
                ),
                "combo_vectors": torch.as_tensor(
                    self.combo_vectors[batch_idx], dtype=torch.float32,
                ),
                "score_changes": torch.as_tensor(
                    self.score_changes[batch_idx], dtype=torch.float32,
                ),
                "q_targets": torch.as_tensor(
                    self.q_targets[batch_idx], dtype=torch.float32,
                ),
            }

    def reset(self) -> None:
        """Reset the write position for a new rollout."""
        self.pos = 0


class CounterfactualBuffer:
    """Stores hypothetical (obs, combo, mode, q_target) examples.

    These are generated by scoring card combinations that the agent
    did *not* play, giving the Q-network many more training signals
    per environment step.
    """

    def __init__(self) -> None:
        self._obs: list[np.ndarray] = []
        self._combos: list[np.ndarray] = []
        self._modes: list[float] = []
        self._targets: list[float] = []

    def add(
        self,
        obs: np.ndarray,
        combo_vector: np.ndarray,
        mode: int,
        q_target: float,
    ) -> None:
        """Append a single counterfactual training example."""
        self._obs.append(obs)
        self._combos.append(combo_vector)
        self._modes.append(float(mode))
        self._targets.append(q_target)

    def __len__(self) -> int:
        return len(self._obs)

    def reset(self) -> None:
        """Clear all stored examples."""
        self._obs.clear()
        self._combos.clear()
        self._modes.clear()
        self._targets.clear()

    def as_tensors(self) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        """Return ``(obs, combos, modes, targets)`` as batched tensors.

        Returns
        -------
        obs:
            Shape ``(N, obs_dim)``.
        combos:
            Shape ``(N, 8)``.
        modes:
            Shape ``(N, 1)``.
        targets:
            Shape ``(N,)``.
        """
        obs = torch.as_tensor(
            np.array(self._obs, dtype=np.float32),
        )
        combos = torch.as_tensor(
            np.array(self._combos, dtype=np.float32),
        )
        modes = torch.as_tensor(
            np.array(self._modes, dtype=np.float32),
        ).unsqueeze(-1)
        targets = torch.as_tensor(
            np.array(self._targets, dtype=np.float32),
        )
        return obs, combos, modes, targets
