"""Economy heuristics and benchmarks for different game phases.

Provides ``ECONOMY_BENCHMARKS``, a ``should_break_threshold`` heuristic,
and ``get_interest_threshold`` which accounts for active vouchers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from balatro.engine.models import GameState


ECONOMY_BENCHMARKS: dict[str, int] = {
    "ante_1_target_money": 10,
    "ante_2_target_money": 20,
    "ante_3_target_money": 25,
    "ante_4_target_money": 30,
    "interest_threshold_base": 25,
    "interest_threshold_seed_money": 50,
    "interest_threshold_money_tree": 100,
    "max_spend_per_shop_early": 8,
    "max_spend_per_shop_late": 15,
    "reroll_budget_early": 5,
    "reroll_budget_late": 10,
}


def get_interest_threshold(state: GameState) -> int:
    """Return the money level at which the player earns maximum interest.

    Accounts for Seed Money (cap ×2) and Money Tree (cap ×4) vouchers.
    """
    cap = state.interest_cap
    return cap * 5


def should_break_threshold(
    joker_tier: float,
    current_money: int,
    current_ante: int,
    threshold: int,
) -> bool:
    """Decide whether to spend below interest threshold for a Joker.

    Rules:
    - Never break for C-tier (< 5.0) or below.
    - Always buy S-tier (>= 9.0) regardless.
    - Early game (ante ≤ 3): only buy A-tier (≥ 7.0).
    - Late game (ante ≥ 5): buy A-tier if recovery is feasible
      (deficit ≤ $10).
    """
    if joker_tier < 5.0:
        return False
    if joker_tier >= 9.0:
        return True
    if current_ante <= 3 and joker_tier < 7.0:
        return False
    if current_ante >= 5 and current_money - threshold >= -10:
        return True
    return False
