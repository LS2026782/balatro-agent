"""Main Gymnasium Env class for Balatro.

Wraps the full Balatro engine (``GameLoop``) in a Gymnasium-compatible
environment with:
- Structured ``Dict`` observation space
- Discrete action space of 496 actions
- Action masking via ``info["action_mask"]``
- Potential-based reward shaping
"""

from __future__ import annotations

import logging
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from balatro.engine.game_loop import GameLoop
from balatro.engine.models import DeckType, GamePhase, GameState, Stake
from balatro.env.action_space import (
    SHOP_EXIT_OFFSET,
    TOTAL_ACTIONS,
    compute_action_mask,
    decode_action,
    encode_action,
)

logger = logging.getLogger(__name__)
from balatro.env.observation import (
    BOSS_BLIND_NAMES,
    CARD_FEATURES,
    CONSUMABLE_FEATURES,
    CONSUMABLE_OBS_SIZE,
    DECK_COMPOSITION_SIZE,
    HAND_FEATURES_SIZE,
    HAND_OBS_SIZE,
    JOKER_FEATURES,
    JOKER_OBS_SIZE,
    MAX_CONSUMABLE_SLOTS,
    MAX_HAND_SIZE,
    MAX_JOKER_SLOTS,
    NUM_BOSS_BLINDS,
    NUM_DECK_TYPES,
    NUM_HAND_TYPES,
    NUM_VOUCHERS,
    SHOP_OBS_SIZE,
    STATUS_SIZE,
    encode_observation,
)
from balatro.env.reward import RewardShaper


class BalatroEnv(gym.Env):  # type: ignore[misc]
    """Gymnasium environment wrapping the Balatro engine."""

    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(
        self,
        deck_type: DeckType = DeckType.RED,
        seed: int | None = None,
        stake: Stake = Stake.WHITE,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.deck_type = deck_type
        self.stake = stake
        self.render_mode = render_mode
        self._seed: int = seed if seed is not None else 0

        self.observation_space = self._build_observation_space()
        self.action_space = spaces.Discrete(TOTAL_ACTIONS)

        self.reward_shaper = RewardShaper()
        self.game: GameLoop | None = None
        self._shop_steps = 0
        self._shop_force_exits = 0
        self._last_phase: GamePhase | None = None
        self._shop_purchased_jokers: set[str] = set()

    # -------------------------------------------------------------------
    # Observation space
    # -------------------------------------------------------------------

    def _build_observation_space(self) -> spaces.Dict:
        """Build the structured observation space."""
        return spaces.Dict({
            "hand": spaces.MultiBinary(HAND_OBS_SIZE),
            "hand_features": spaces.Box(
                0, 1, shape=(HAND_FEATURES_SIZE,), dtype=np.float32,
            ),
            "jokers": spaces.MultiBinary(JOKER_OBS_SIZE),
            "consumables": spaces.MultiBinary(CONSUMABLE_OBS_SIZE),
            "deck_composition": spaces.Box(
                0, 4, shape=(DECK_COMPOSITION_SIZE,), dtype=np.float32,
            ),
            "status": spaces.Box(
                0, 1, shape=(STATUS_SIZE,), dtype=np.float32,
            ),
            "boss_blind": spaces.MultiBinary(NUM_BOSS_BLINDS),
            "hand_levels": spaces.Box(
                0, 1, shape=(NUM_HAND_TYPES,), dtype=np.float32,
            ),
            "vouchers": spaces.MultiBinary(NUM_VOUCHERS),
            "shop": spaces.MultiBinary(SHOP_OBS_SIZE),
            "deck_type_encoding": spaces.MultiBinary(NUM_DECK_TYPES),
        })

    # -------------------------------------------------------------------
    # Gymnasium API
    # -------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Reset the environment for a new run."""
        super().reset(seed=seed)

        if seed is not None:
            self._seed = seed
        else:
            self._seed = self.np_random.integers(0, 2**31)  # type: ignore[union-attr]

        self.game = GameLoop(self.deck_type, int(self._seed), self.stake)
        state = self.game.initialize_run()
        self.reward_shaper.reset()
        self._shop_steps = 0
        self._shop_force_exits = 0
        self._last_phase = state.game_phase
        self._shop_purchased_jokers = set()

        obs = encode_observation(state)
        info: dict[str, Any] = {
            "action_mask": compute_action_mask(state),
            "game_phase": state.game_phase.value,
        }
        return obs, info

    def step(
        self, action: int,
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Execute an action and return (obs, reward, terminated, truncated, info).

        Invalid actions (wrong phase, out-of-bounds indices) are treated
        as no-ops so that ``gymnasium.utils.env_checker`` can validate
        the environment with randomly sampled actions.
        """
        assert self.game is not None, "Must call reset() before step()"

        state = self.game.state_manager.state
        pre_phase = state.game_phase
        pre_score = state.current_score

        _MAX_SHOP_STEPS = 50
        if pre_phase == GamePhase.SHOP:
            self._shop_steps += 1
            if self._shop_steps > _MAX_SHOP_STEPS:
                self._shop_force_exits += 1
                logger.debug(
                    "Shop step limit (%d) exceeded — forcing shop exit "
                    "(force-exit #%d this game)",
                    _MAX_SHOP_STEPS,
                    self._shop_force_exits,
                )
                action = SHOP_EXIT_OFFSET

        decoded = decode_action(int(action))

        _pre_n_jokers = len(state.jokers)
        _pre_sell_name: str | None = None
        shop_sub = decoded.get("shop_action", "")
        if pre_phase == GamePhase.SHOP and shop_sub == "sell":
            sell_idx = decoded.get("target_index", -1)
            if 0 <= sell_idx < len(state.jokers):
                _pre_sell_name = state.jokers[sell_idx].name

        try:
            state, raw_reward, done, step_info = self.game.step(decoded)
        except (AssertionError, ValueError, IndexError):
            state = self.game.state_manager.state
            raw_reward = 0.0
            done = state.game_phase == GamePhase.GAME_OVER
            step_info = {}

        buy_sell_penalty = 0.0
        if pre_phase == GamePhase.SHOP:
            if (
                shop_sub == "buy"
                and len(state.jokers) > _pre_n_jokers
            ):
                self._shop_purchased_jokers.add(state.jokers[-1].name)
            if (
                shop_sub == "sell"
                and _pre_sell_name is not None
                and len(state.jokers) < _pre_n_jokers
                and _pre_sell_name in self._shop_purchased_jokers
            ):
                buy_sell_penalty = -2.0
                self._shop_purchased_jokers.discard(_pre_sell_name)

        if pre_phase != GamePhase.SHOP and state.game_phase == GamePhase.SHOP:
            self._shop_steps = 0
        if pre_phase == GamePhase.SHOP and state.game_phase != GamePhase.SHOP:
            self._shop_purchased_jokers.clear()

        self._last_phase = state.game_phase

        score_change = float(state.current_score - pre_score)

        obs = encode_observation(state)
        shaped_reward = self.reward_shaper.compute(
            state, raw_reward, done, action_info=decoded,
        ) + buy_sell_penalty

        won = (
            done
            and state.game_phase == GamePhase.GAME_OVER
            and state.current_ante >= 8
            and not state.is_endless
        )

        info: dict[str, Any] = {
            "action_mask": compute_action_mask(state),
            "game_phase": state.game_phase.value,
            "score_change": score_change,
            "won": won,
            **step_info,
        }
        return obs, shaped_reward, done, False, info
