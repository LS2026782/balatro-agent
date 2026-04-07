"""Money management, interest calculations, and payouts.

Provides ``EconomyManager`` which handles all money operations in a run,
including end-of-round payout calculation, spending validation, and
Green Deck special mechanics.
"""

from __future__ import annotations

from balatro.engine.constants import (
    BLIND_REWARDS,
    INTEREST_THRESHOLD,
)
from balatro.engine.models import (
    BlindType,
    DeckType,
    Enhancement,
    GameState,
    JokerCard,
)


class EconomyManager:
    """Handles all money operations in a run."""

    def calculate_end_of_round_payout(
        self,
        state: GameState,
        blind_type: BlindType,
    ) -> int:
        """Calculate total money earned after clearing a blind.

        Components:
        1. Base blind reward (from BLIND_REWARDS)
        2. Interest ($1 per $5 held, capped by state.interest_cap)
           - Green Deck earns NO interest
        3. Remaining hands bonus ($1 per unused hand)
        4. Joker end-of-round money effects
        5. Gold cards held in hand ($3 each)
        """
        payout = 0

        payout += BLIND_REWARDS.get(blind_type.name, 5)

        if state.deck_type != DeckType.GREEN:
            interest = min(
                state.money // INTEREST_THRESHOLD,
                state.interest_cap,
            )
            payout += interest

        payout += state.hands_remaining

        for joker in state.jokers:
            payout += self._get_joker_end_of_round_money(joker, state)

        for card in state.hand:
            if card.enhancement == Enhancement.GOLD:
                payout += 3

        return payout

    def apply_payout(self, state: GameState, blind_type: BlindType) -> int:
        """Calculate payout and add it to state.money. Returns payout."""
        payout = self.calculate_end_of_round_payout(state, blind_type)
        state.money += payout
        return payout

    def can_spend(self, state: GameState, amount: int) -> bool:
        """Check if the player can afford *amount*.

        Credit Card voucher allows debt down to -$20.
        """
        min_money = -20 if self._has_credit_card(state) else 0
        return state.money - amount >= min_money

    def spend(self, state: GameState, amount: int) -> bool:
        """Deduct *amount* from state.money if affordable. Returns success."""
        if not self.can_spend(state, amount):
            return False
        state.money -= amount
        return True

    def apply_green_deck_hand_bonus(self, state: GameState) -> None:
        """Green Deck: earn $2 per remaining hand at end of round.

        This replaces interest for the Green Deck.
        """
        if state.deck_type == DeckType.GREEN:
            state.money += state.hands_remaining * 2

    def apply_green_deck_discard_penalty(self, state: GameState) -> None:
        """Green Deck: lose $1 per discard used."""
        if state.deck_type == DeckType.GREEN:
            state.money -= 1

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _get_joker_end_of_round_money(
        joker: JokerCard,
        state: GameState,
    ) -> int:
        """Return money earned by a single Joker at end of round."""
        name = joker.name
        if name == "Golden Joker":
            return 4
        if name == "Rocket":
            return int(joker.internal_value) if joker.internal_value else 1
        if name == "Satellite":
            return int(joker.internal_value)
        if name == "Delayed Gratification":
            return 2 * state.discards_remaining
        if name == "Cloud 9":
            from balatro.engine.models import Rank
            return sum(1 for c in state.full_deck if c.rank == Rank.NINE)
        if name == "To the Moon":
            return max(0, state.money) // 5
        return 0

    @staticmethod
    def _has_credit_card(state: GameState) -> bool:
        """Check if Credit Card Joker is active."""
        return any(j.name == "Credit Card" for j in state.jokers)
