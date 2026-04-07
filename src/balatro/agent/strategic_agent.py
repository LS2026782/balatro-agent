"""Strategic agent for BLIND_SELECT, SHOP, and PACK_OPEN phases.

The Strategic Agent handles all non-HAND decisions:
- **BLIND_SELECT**: Play or skip the current blind.
- **SHOP**: Buy/sell Jokers, reroll, use consumables, rearrange, exit.
- **PACK_OPEN**: Select a card from a pack or skip.

It observes the full game state including economy, Joker rack, ante
progression, and available shop items.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from balatro.agent.networks import BalatroActorCritic
from balatro.env.action_space import (
    BLIND_SELECT_OFFSET,
    DISCARD_OFFSET,
    TOTAL_ACTIONS,
    compute_action_mask,
    decode_action,
)
from balatro.engine.models import GamePhase, GameState


_NON_HAND_PHASES = frozenset({
    GamePhase.BLIND_SELECT,
    GamePhase.SHOP,
    GamePhase.PACK_OPEN,
})


class StrategicAgent:
    """Policy wrapper that acts during BLIND_SELECT, SHOP, and PACK_OPEN.

    Parameters
    ----------
    network:
        Shared actor-critic network.
    device:
        Torch device for inference.
    """

    def __init__(
        self,
        network: BalatroActorCritic,
        device: torch.device | None = None,
    ) -> None:
        self.network = network
        self.device = device or torch.device("cpu")

    def is_active(self, state: GameState) -> bool:
        """Return ``True`` when the game is in a non-HAND phase."""
        return state.game_phase in _NON_HAND_PHASES

    def select_action(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray,
        *,
        deterministic: bool = False,
    ) -> tuple[int, float]:
        """Choose a strategic-phase action.

        Parameters
        ----------
        obs:
            Flattened observation vector.
        action_mask:
            Full 496-element binary mask.
        deterministic:
            If ``True``, take the argmax action (greedy).

        Returns
        -------
        action:
            Discrete action index.
        log_prob:
            Log-probability of the selected action.
        """
        strat_mask = self._strategic_phase_mask(action_mask)

        obs_t = torch.as_tensor(
            obs, dtype=torch.float32, device=self.device,
        ).unsqueeze(0)
        mask_t = torch.as_tensor(
            strat_mask, dtype=torch.float32, device=self.device,
        ).unsqueeze(0)

        was_training = self.network.training
        self.network.eval()
        with torch.no_grad():
            logits, _ = self.network(obs_t, mask_t, phase="strategic")
            dist = torch.distributions.Categorical(logits=logits)

            if deterministic:
                action = logits.argmax(dim=-1)
            else:
                action = dist.sample()

            log_prob = dist.log_prob(action)
        if was_training:
            self.network.train()

        return int(action.item()), float(log_prob.item())

    def get_value(self, obs: np.ndarray) -> float:
        """Return the value estimate for a given observation."""
        obs_t = torch.as_tensor(
            obs, dtype=torch.float32, device=self.device,
        ).unsqueeze(0)
        with torch.no_grad():
            _, value = self.network(obs_t, phase="strategic")
        return float(value.item())

    @staticmethod
    def _strategic_phase_mask(full_mask: np.ndarray) -> np.ndarray:
        """Zero out all HAND-phase actions, keeping only strategic ones."""
        strat_mask = full_mask.copy()
        hand_end = DISCARD_OFFSET + 218
        strat_mask[:hand_end] = 0
        return strat_mask
