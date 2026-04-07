"""Reward shaping and potential-based reward functions.

Implements the potential-based reward shaping formula:

    R_shaped = r_env + γ·Φ(s') − Φ(s)

Environmental rewards:
  - Defeating a blind:  +1.0
  - Winning (Ante 8):   +100.0
  - Losing (game over): −10.0
  - All other actions:    0.0

The potential function Φ(s) relies exclusively on **objective,
immutable progression metrics** — no subjective Joker tier lists or
rarity-based heuristics.  This prevents reward hacking where the
agent manipulates the shop for high-tier Jokers instead of
progressing through blinds (see AUDIT_REMEDIATION_GUIDE.md §
"Mitigation of Reward Hacking in Potential-Based Shaping").

Objective components of Φ(s):
  1. Ante progression — primary run-progress signal
  2. Interest economy — compound earning potential from banked money
  3. Hand level investment — total scoring power gained from upgrades
  4. Joker slot utilization — count of equipped Jokers (no quality judgment)
  5. Score momentum — in-round progress toward the current blind target
"""

from __future__ import annotations

from typing import Any

from balatro.engine.models import GamePhase, GameState


# -----------------------------------------------------------------------
# RewardShaper
# -----------------------------------------------------------------------


class RewardShaper:
    """Dense reward shaping using the potential-based method."""

    def __init__(self, gamma: float = 0.99) -> None:
        self.gamma = gamma
        self.prev_potential: float = 0.0
        self._prev_ante: int = 0
        self._prev_phase: GamePhase = GamePhase.BLIND_SELECT

    def reset(self) -> None:
        """Reset internal state for a new episode."""
        self.prev_potential = 0.0
        self._prev_ante = 0
        self._prev_phase = GamePhase.BLIND_SELECT

    @staticmethod
    def _is_blind_skip(action_info: dict[str, Any] | None) -> bool:
        """Return ``True`` if the action is a blind-select skip."""
        if action_info is None:
            return False
        return (
            action_info.get("type") == "select_blind"
            and action_info.get("action") == "skip"
        )

    def compute(
        self,
        state: GameState,
        raw_reward: float,
        done: bool,
        action_info: dict[str, Any] | None = None,
    ) -> float:
        """Compute the shaped reward: ``r_env + γ·Φ(s') − Φ(s)``.

        If the agent just skipped a blind, the shaped reward is forced
        to 0.0 so the potential differential cannot teach the agent
        that skipping is free reward.  The internal potential state
        still updates normally.
        """
        env_reward = self._environmental_reward(state, done)
        current_potential = self._potential(state) if not done else 0.0
        shaped = (
            env_reward
            + self.gamma * current_potential
            - self.prev_potential
        )
        self.prev_potential = current_potential
        self._prev_ante = state.current_ante
        self._prev_phase = state.game_phase

        if self._is_blind_skip(action_info):
            return 0.0
        return shaped

    # -------------------------------------------------------------------
    # Environmental reward
    # -------------------------------------------------------------------

    def _environmental_reward(self, state: GameState, done: bool) -> float:
        """Sparse environmental reward signal."""
        if done:
            if state.current_ante > 8:
                return 100.0
            return -10.0

        if state.current_ante > self._prev_ante:
            return 1.0

        if (
            self._prev_phase == GamePhase.HAND
            and state.game_phase == GamePhase.SHOP
        ):
            return 1.0

        return 0.0

    # -------------------------------------------------------------------
    # Potential function Φ(s) — objective metrics only
    # -------------------------------------------------------------------

    def _potential(self, state: GameState) -> float:
        """Evaluate state desirability using objective progression metrics.

        Every component is derived from measurable game quantities — no
        Joker name lookups, no tier lists, no rarity-based bonuses.
        """
        phi = 0.0

        # 1. Ante progression (dominant signal, 0–80+ over a full run)
        phi += state.current_ante * 10.0

        # 2. Interest economy
        #    Balatro awards $1 per $5 held each round, capped at
        #    interest_cap (typically $5, requiring $25 to saturate).
        interest_threshold = state.interest_cap * 5
        interest_earning = min(state.money // 5, state.interest_cap)
        phi += interest_earning * 2.0
        if state.money < interest_threshold:
            phi -= (interest_threshold - state.money) * 0.1

        # 3. Hand level investment
        #    Planet card upgrades add chips_per_level and mult_per_level
        #    at each level.  We value the total accumulated scoring
        #    improvement across all hand types.
        if state.hand_levels:
            total_upgrade_value = sum(
                (hl.level - 1) * (hl.chips_per_level + hl.mult_per_level * 10)
                for hl in state.hand_levels.values()
            )
            phi += total_upgrade_value * 0.01

        # 4. Joker slot utilization (count only — no quality judgment)
        phi += len(state.jokers) * 2.0

        # 5. Score momentum toward current blind target
        if state.blind_target > 0 and state.current_score > 0:
            progress = min(state.current_score / state.blind_target, 1.0)
            phi += progress * 5.0

        return phi
