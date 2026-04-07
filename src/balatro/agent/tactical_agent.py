"""Tactical agent for HAND-phase decision making.

The Tactical Agent handles the HAND phase exclusively, evaluating all
legal card combinations via a DouZero-style ``TacticalQNetwork`` and
selecting the highest-scoring one.  The result is a legacy flat action
index so the environment's ``step()`` function is unchanged.

It delegates all non-HAND actions to the Strategic Agent.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from balatro.agent.networks import BalatroActorCritic, TacticalQNetwork
from balatro.engine.models import GamePhase, GameState
from balatro.engine.scoring import score_hand_hypothetical
from balatro.env.action_space import (
    DISCARD_OFFSET,
    PLAY_OFFSET,
    TOTAL_ACTIONS,
    _COMBO_LIST,
    decode_action,
    factored_to_flat_index,
)

_MAX_SELECT: int = 5
_LOGIT_CLAMP: float = 5.0


def _derive_card_validity(action_mask: np.ndarray) -> np.ndarray:
    """Derive a per-slot validity mask from the full action mask.

    Card slot *i* is valid iff the single-card play action for that
    slot is legal.  The first 8 entries in the play range correspond
    to 1-card plays for slots 0–7.
    """
    return action_mask[PLAY_OFFSET:PLAY_OFFSET + 8].astype(np.float32)


def _derive_mode_validity(action_mask: np.ndarray) -> np.ndarray:
    """Derive play/discard validity from the full action mask.

    Play is always available in HAND phase.  Discard is available
    iff any discard action is legal.
    """
    play_ok = 1.0
    discard_ok = float(action_mask[DISCARD_OFFSET:DISCARD_OFFSET + 218].any())
    return np.array([play_ok, discard_ok], dtype=np.float32)


def _enforce_card_constraints(
    card_mask: torch.Tensor,
    card_logits: torch.Tensor,
    card_valid: torch.Tensor,
) -> torch.Tensor:
    """Post-sampling constraint enforcement for card selection.

    * If 0 cards selected: force-select the valid card with the
      highest logit value.
    * If >5 cards selected: keep only the top 5 by logit value.
    """
    n_selected = card_mask.sum().int().item()

    if n_selected == 0:
        masked_logits = card_logits.clone()
        masked_logits[card_valid == 0] = float("-inf")
        best = masked_logits.argmax()
        card_mask = card_mask.clone()
        card_mask[best] = 1.0
    elif n_selected > _MAX_SELECT:
        selected_idx = card_mask.nonzero(as_tuple=True)[0]
        selected_logits = card_logits[selected_idx]
        _, keep_order = selected_logits.topk(_MAX_SELECT)
        keep_idx = selected_idx[keep_order]
        card_mask = torch.zeros_like(card_mask)
        card_mask[keep_idx] = 1.0

    return card_mask


def _enumerate_legal_hand_actions(
    action_mask: np.ndarray,
) -> list[tuple[int, np.ndarray, int]]:
    """Extract all legal HAND-phase actions from the action mask.

    Returns a list of ``(flat_idx, combo_vec_8, mode)`` tuples.
    ``combo_vec_8`` is an 8-element float32 binary array and
    ``mode`` is 0 (play) or 1 (discard).
    """
    results: list[tuple[int, np.ndarray, int]] = []
    for offset, mode in ((PLAY_OFFSET, 0), (DISCARD_OFFSET, 1)):
        for rel in range(218):
            flat = offset + rel
            if action_mask[flat]:
                decoded = decode_action(flat)
                combo = np.zeros(8, dtype=np.float32)
                for idx in decoded.get("card_indices", []):
                    if 0 <= idx < 8:
                        combo[idx] = 1.0
                results.append((flat, combo, mode))
    return results


class TacticalAgent:
    """Policy wrapper that acts only during the HAND phase.

    Uses a ``TacticalQNetwork`` to evaluate all legal card
    combinations and selects the best one.

    Parameters
    ----------
    network:
        Shared actor-critic network (kept for value estimation).
    q_network:
        DouZero-style Q-value network for combination evaluation.
    device:
        Torch device for inference.
    temperature:
        Softmax temperature.  ``0`` → greedy argmax,
        ``> 0`` → Boltzmann exploration.
    """

    def __init__(
        self,
        network: BalatroActorCritic,
        q_network: TacticalQNetwork | None = None,
        device: torch.device | None = None,
        temperature: float = 1.0,
        use_scoring: bool = False,
    ) -> None:
        self.network = network
        self.q_network = q_network
        self.device = device or torch.device("cpu")
        self.temperature = temperature
        self.use_scoring = use_scoring
        self.last_card_mask: np.ndarray | None = None
        self.last_mode: int = 0
        self.last_q_values: np.ndarray | None = None
        self.last_selected_idx: int = 0
        self.last_score: float = 0.0

    def is_active(self, state: GameState) -> bool:
        """Return ``True`` when the game is in the HAND phase."""
        return state.game_phase == GamePhase.HAND

    def select_action(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray,
        *,
        deterministic: bool = False,
    ) -> tuple[int, float]:
        """Choose a HAND-phase action via Q-value combination evaluation.

        Parameters
        ----------
        obs:
            Flattened observation vector.
        action_mask:
            Full 496-element binary mask.
        deterministic:
            If ``True``, use greedy argmax regardless of temperature.

        Returns
        -------
        action:
            Legacy flat action index (compatible with env.step).
        log_prob:
            Log-probability from the softmax distribution over Q-values.
        """
        if self.q_network is None:
            return self._select_action_fallback(obs, action_mask,
                                                deterministic=deterministic)

        legal = _enumerate_legal_hand_actions(action_mask)
        if not legal:
            self.last_card_mask = np.zeros(8, dtype=np.float32)
            self.last_mode = 0
            self.last_q_values = np.array([], dtype=np.float32)
            self.last_selected_idx = 0
            return int(np.argmax(action_mask)), 0.0

        flat_indices = [t[0] for t in legal]
        combos = np.array([t[1] for t in legal], dtype=np.float32)
        modes_arr = np.array([t[2] for t in legal], dtype=np.float32)

        obs_t = torch.as_tensor(
            obs, dtype=torch.float32, device=self.device,
        )
        combos_t = torch.as_tensor(combos, device=self.device)
        modes_t = torch.as_tensor(
            modes_arr, dtype=torch.float32, device=self.device,
        ).unsqueeze(-1)

        was_training = self.q_network.training
        self.q_network.eval()
        with torch.no_grad():
            q_values = self.q_network.evaluate_combinations(
                obs_t, combos_t, modes_t,
            )
        if was_training:
            self.q_network.train()

        self.last_q_values = q_values.cpu().numpy()

        use_greedy = deterministic or self.temperature == 0.0

        if use_greedy:
            sel_idx = int(q_values.argmax().item())
            log_prob = 0.0
        else:
            scaled = q_values / self.temperature
            log_probs = scaled - scaled.logsumexp(dim=0)
            dist = torch.distributions.Categorical(logits=scaled)
            sel_idx = int(dist.sample().item())
            log_prob = float(log_probs[sel_idx].item())

        self.last_selected_idx = sel_idx
        self.last_card_mask = combos[sel_idx].copy()
        self.last_mode = int(modes_arr[sel_idx])

        return flat_indices[sel_idx], log_prob

    def select_action_scored(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray,
        game_state: GameState,
        *,
        deterministic: bool = True,
    ) -> tuple[int, float]:
        """Two-stage tactical selection: policy picks play/discard, scorer picks cards.

        Stage 1: The policy's mode head decides play vs discard.
        Stage 2: If play, the deterministic scorer picks the best combo.
                 If discard, the policy's card head picks which cards.

        Parameters
        ----------
        obs:
            Flattened observation vector.
        action_mask:
            Full 496-element binary mask.
        game_state:
            Current ``GameState`` (needed for hand cards and levels).
        deterministic:
            If ``True``, use greedy argmax for mode/card decisions.

        Returns
        -------
        action:
            Legacy flat action index.
        log_prob:
            Always ``0.0`` (deterministic for inference).
        """
        obs_t = torch.as_tensor(
            obs, dtype=torch.float32, device=self.device,
        ).unsqueeze(0)

        was_training = self.network.training
        self.network.eval()
        with torch.no_grad():
            card_logits, mode_logits, _ = (
                self.network.forward_factored_tactical(obs_t)
            )
        if was_training:
            self.network.train()

        card_logits = card_logits.squeeze(0).clamp(
            -_LOGIT_CLAMP, _LOGIT_CLAMP,
        )
        mode_logits = mode_logits.squeeze(0)

        card_valid = torch.as_tensor(
            action_mask[PLAY_OFFSET:PLAY_OFFSET + 8],
            dtype=torch.float32, device=self.device,
        )
        discard_ok = float(
            action_mask[DISCARD_OFFSET:DISCARD_OFFSET + 218].any(),
        )
        mode_valid = torch.tensor(
            [1.0, discard_ok], device=self.device,
        )
        card_logits = card_logits.masked_fill(card_valid == 0, -1e8)
        mode_logits = mode_logits.masked_fill(
            mode_valid == 0, float("-inf"),
        )

        if deterministic:
            mode_int = int(mode_logits.argmax().item())
        else:
            mode_dist = torch.distributions.Categorical(
                logits=mode_logits,
            )
            mode_int = int(mode_dist.sample().item())

        if mode_int == 1:
            card_dist = torch.distributions.Bernoulli(
                logits=card_logits,
            )
            if deterministic:
                card_mask_t = (
                    (torch.sigmoid(card_logits) > 0.5).float()
                    * card_valid
                )
            else:
                card_mask_t = card_dist.sample() * card_valid
            card_mask_t = _enforce_card_constraints(
                card_mask_t, card_logits, card_valid,
            )
            flat_idx = factored_to_flat_index(
                card_mask_t.int().tolist(), 1,
            )
            self.last_card_mask = card_mask_t.cpu().numpy()
            self.last_mode = 1
            self.last_score = 0.0
            self.last_selected_idx = 0
            return flat_idx, 0.0

        hand = list(game_state.hand)
        hand_levels = game_state.hand_levels

        best_flat = -1
        best_score = -1.0
        best_combo = np.zeros(8, dtype=np.float32)

        for rel in range(min(218, len(_COMBO_LIST))):
            flat = PLAY_OFFSET + rel
            if not action_mask[flat]:
                continue
            combo = _COMBO_LIST[rel]
            cards = [hand[i] for i in combo if i < len(hand)]
            if not cards:
                continue
            score = float(score_hand_hypothetical(cards, hand_levels))
            if score > best_score:
                best_score = score
                best_flat = flat
                best_combo = np.zeros(8, dtype=np.float32)
                for idx in combo:
                    best_combo[idx] = 1.0

        if best_flat < 0:
            legal = np.nonzero(action_mask)[0]
            best_flat = int(legal[0]) if len(legal) > 0 else 0
            best_score = 0.0

        self.last_card_mask = best_combo
        self.last_mode = 0
        self.last_score = best_score
        self.last_selected_idx = 0

        return best_flat, 0.0

    def _select_action_fallback(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray,
        *,
        deterministic: bool = False,
    ) -> tuple[int, float]:
        """Bernoulli fallback when no Q-network is available."""
        card_valid = _derive_card_validity(action_mask)
        mode_valid = _derive_mode_validity(action_mask)

        obs_t = torch.as_tensor(
            obs, dtype=torch.float32, device=self.device,
        ).unsqueeze(0)

        was_training = self.network.training
        self.network.eval()
        with torch.no_grad():
            card_logits, mode_logits, _ = (
                self.network.forward_factored_tactical(obs_t)
            )
        if was_training:
            self.network.train()

        card_logits = card_logits.squeeze(0)
        mode_logits = mode_logits.squeeze(0)

        card_valid_t = torch.as_tensor(
            card_valid, dtype=torch.float32, device=self.device,
        )
        mode_valid_t = torch.as_tensor(
            mode_valid, dtype=torch.float32, device=self.device,
        )

        card_logits = card_logits.clamp(-_LOGIT_CLAMP, _LOGIT_CLAMP)
        card_logits = card_logits.masked_fill(card_valid_t == 0, -1e8)
        mode_logits = mode_logits.masked_fill(mode_valid_t == 0, float("-inf"))

        card_dist = torch.distributions.Bernoulli(logits=card_logits)
        mode_dist = torch.distributions.Categorical(logits=mode_logits)

        if deterministic:
            card_mask_t = (torch.sigmoid(card_logits) > 0.5).float()
            mode_t = mode_logits.argmax()
        else:
            card_mask_t = card_dist.sample()
            mode_t = mode_dist.sample()

        card_mask_t = card_mask_t * card_valid_t
        card_mask_t = _enforce_card_constraints(
            card_mask_t, card_logits, card_valid_t,
        )

        card_lp = card_dist.log_prob(card_mask_t).sum()
        mode_lp = mode_dist.log_prob(mode_t)
        log_prob = (card_lp + mode_lp).item()

        card_mask_list = card_mask_t.int().tolist()
        mode_int = int(mode_t.item())

        flat_idx = factored_to_flat_index(card_mask_list, mode_int)

        self.last_card_mask = card_mask_t.cpu().numpy()
        self.last_mode = mode_int

        return flat_idx, float(log_prob)

    def get_value(self, obs: np.ndarray) -> float:
        """Return the value estimate for a given observation."""
        obs_t = torch.as_tensor(
            obs, dtype=torch.float32, device=self.device,
        ).unsqueeze(0)
        with torch.no_grad():
            _, _, value = (
                self.network.forward_factored_tactical(obs_t)
            )
        return float(value.item())

    @staticmethod
    def _hand_phase_mask(full_mask: np.ndarray) -> np.ndarray:
        """Zero out all non-HAND actions, keeping only play/discard."""
        hand_mask = np.zeros_like(full_mask)
        hand_end = DISCARD_OFFSET + 218
        hand_mask[:hand_end] = full_mask[:hand_end]
        return hand_mask
