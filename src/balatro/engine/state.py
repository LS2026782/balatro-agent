"""GameState container and state transition logic.

Implements the GameStateManager that wraps GameState and enforces
valid state machine transitions through every game phase.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from balatro.engine.constants import (
    ANTE_BASE_SCORES,
    BLIND_REWARDS,
    BLIND_SCORE_MULTIPLIERS,
    MAX_CARDS_PLAYED,
    STARTING_DISCARDS,
    STARTING_HANDS,
)
from balatro.engine.events import EventBus, EventType
from balatro.engine.hand_evaluator import evaluate_hand
from balatro.engine.models import (
    BlindType,
    Card,
    GamePhase,
    GameState,
    JokerCard,
    JokerRarity,
)
from balatro.engine.scoring import ScoringEngine


class ActionResult(BaseModel):
    """Result of a game action with success/failure and state change details."""

    success: bool
    message: str = ""
    score: int = 0
    game_over: bool = False
    blind_defeated: bool = False


class GameStateManager:
    """Manages game state transitions and validates all actions.

    Every action is validated against the current phase before execution.
    A full action history is maintained for replay and debugging.
    """

    def __init__(self, state: GameState, event_bus: EventBus) -> None:
        self.state = state
        self.events = event_bus
        self.action_history: list[dict[str, Any]] = []

    # -------------------------------------------------------------------
    # Public action methods
    # -------------------------------------------------------------------

    def select_blind(self, action: str) -> ActionResult:
        """Handle blind selection: 'play' or 'skip'."""
        assert self.state.game_phase == GamePhase.BLIND_SELECT, (
            f"Cannot select blind in phase {self.state.game_phase}"
        )
        assert action in ("play", "skip"), f"Invalid blind action: {action}"

        if action == "skip":
            return self._skip_blind()

        return self._play_blind()

    def play_hand(self, card_indices: list[int]) -> ActionResult:
        """Play selected cards as a poker hand."""
        assert self.state.game_phase == GamePhase.HAND, (
            f"Cannot play hand in phase {self.state.game_phase}"
        )
        assert 1 <= len(card_indices) <= MAX_CARDS_PLAYED, (
            f"Must play 1-{MAX_CARDS_PLAYED} cards, got {len(card_indices)}"
        )
        assert all(0 <= i < len(self.state.hand) for i in card_indices), (
            "Card index out of range"
        )

        played = self._extract_cards(card_indices)
        self.state.played_cards = played

        evaluation = evaluate_hand(played)
        ht_name = evaluation.hand_type.name
        self.state.hand_play_counts[ht_name] = (
            self.state.hand_play_counts.get(ht_name, 0) + 1
        )

        engine = ScoringEngine(self.state, self.events)
        result = engine.score_hand(evaluation)
        score = result.total_score

        self.state.current_score += score
        self.state.hands_remaining -= 1

        self.events.emit(
            EventType.HAND_PLAYED, state=self.state, cards=played, score=score,
        )

        self.state.discard_pile.extend(played)
        self.state.played_cards = []

        if self.state.current_score >= self.state.blind_target:
            return self._handle_blind_defeated(card_indices, score)

        if self.state.hands_remaining <= 0:
            return self._handle_game_over(card_indices, score)

        self._draw_to_hand_size()
        self._record_action("play_hand", {"card_indices": card_indices, "score": score})
        return ActionResult(success=True, message=f"Scored {score}", score=score)

    def discard_cards(self, card_indices: list[int]) -> ActionResult:
        """Discard selected cards and draw replacements."""
        assert self.state.game_phase == GamePhase.HAND, (
            f"Cannot discard in phase {self.state.game_phase}"
        )
        assert self.state.discards_remaining > 0, "No discards remaining"
        assert 1 <= len(card_indices) <= MAX_CARDS_PLAYED, (
            f"Must discard 1-{MAX_CARDS_PLAYED} cards, got {len(card_indices)}"
        )
        assert all(0 <= i < len(self.state.hand) for i in card_indices), (
            "Card index out of range"
        )

        discarded = self._extract_cards(card_indices)
        self.state.discard_pile.extend(discarded)
        self.state.discards_remaining -= 1

        for card in discarded:
            self.events.emit(EventType.CARD_DISCARDED, state=self.state, card=card)

        self._draw_to_hand_size()
        self._record_action("discard_cards", {"card_indices": card_indices})
        return ActionResult(
            success=True, message=f"Discarded {len(discarded)} cards",
        )

    def shop_action(self, action_type: str, target_index: int = 0) -> ActionResult:
        """Handle shop actions: buy, sell, reroll, use_consumable, rearrange_jokers, exit."""
        assert self.state.game_phase == GamePhase.SHOP, (
            f"Cannot perform shop action in phase {self.state.game_phase}"
        )

        if action_type == "exit":
            self._advance_blind()
            if self.state.game_phase != GamePhase.GAME_OVER:
                self.state.game_phase = GamePhase.BLIND_SELECT
            self.events.emit(EventType.SHOP_EXITED, state=self.state)
            self._record_action("shop_action", {"action_type": action_type})
            return ActionResult(success=True, message="Exited shop")

        if action_type == "buy":
            return self._handle_shop_buy(target_index)

        if action_type == "sell":
            return self._handle_shop_sell(target_index)

        self._record_action("shop_action", {
            "action_type": action_type, "target_index": target_index,
        })
        return ActionResult(
            success=True, message=f"Shop action: {action_type}",
        )

    # -------------------------------------------------------------------
    # Shop buy / sell helpers
    # -------------------------------------------------------------------

    def _handle_shop_buy(self, target_index: int) -> ActionResult:
        """Buy an item from the shop at the given slot index."""
        if target_index < 0 or target_index >= len(self.state.shop_slots):
            self._record_action("shop_action", {
                "action_type": "buy", "target_index": target_index,
                "success": False,
            })
            return ActionResult(success=False, message="Invalid shop slot")

        item = self.state.shop_slots[target_index]
        cost = getattr(item, "cost", 0)

        if self.state.money < cost:
            self._record_action("shop_action", {
                "action_type": "buy", "target_index": target_index,
                "success": False,
            })
            return ActionResult(
                success=False, message="Not enough money",
            )

        item_type = getattr(item, "item_type", "unknown")
        item_name = getattr(item, "name", "item")

        if item_type == "joker":
            if len(self.state.jokers) >= self.state.max_joker_slots:
                self._record_action("shop_action", {
                    "action_type": "buy", "target_index": target_index,
                    "success": False,
                })
                return ActionResult(
                    success=False, message="Joker slots full",
                )
            joker = self._joker_from_shop_item(item)
            self.state.money -= cost
            self.state.jokers.append(joker)
            self.state.shop_slots.pop(target_index)
            self.events.emit(
                EventType.JOKER_ADDED, state=self.state, joker=joker,
            )
        else:
            self.state.money -= cost
            self.state.shop_slots.pop(target_index)

        self.events.emit(
            EventType.ITEM_PURCHASED, state=self.state,
        )
        self._record_action("shop_action", {
            "action_type": "buy", "target_index": target_index,
            "item_name": item_name,
        })
        return ActionResult(
            success=True, message=f"Bought {item_name}",
        )

    def _handle_shop_sell(self, target_index: int) -> ActionResult:
        """Sell a joker from the rack at the given index."""
        if target_index < 0 or target_index >= len(self.state.jokers):
            self._record_action("shop_action", {
                "action_type": "sell", "target_index": target_index,
                "success": False,
            })
            return ActionResult(
                success=False, message="Invalid joker index",
            )

        joker = self.state.jokers.pop(target_index)
        sell_value = joker.sell_value if joker.sell_value > 0 else max(
            1, joker.cost // 2,
        )
        self.state.money += sell_value

        self.events.emit(
            EventType.JOKER_SOLD, state=self.state, joker=joker,
        )
        self._record_action("shop_action", {
            "action_type": "sell", "target_index": target_index,
            "joker_name": joker.name, "sell_value": sell_value,
        })
        return ActionResult(
            success=True,
            message=f"Sold {joker.name} for ${sell_value}",
        )

    @staticmethod
    def _joker_from_shop_item(item: Any) -> JokerCard:
        """Convert a ShopItem to a JokerCard for the joker rack."""
        rarity_str = getattr(item, "rarity", "common").upper()
        rarity_map: dict[str, JokerRarity] = {
            "COMMON": JokerRarity.COMMON,
            "UNCOMMON": JokerRarity.UNCOMMON,
            "RARE": JokerRarity.RARE,
            "LEGENDARY": JokerRarity.LEGENDARY,
        }
        rarity = rarity_map.get(rarity_str, JokerRarity.COMMON)
        cost = getattr(item, "cost", 0)
        name = getattr(item, "name", "Joker")
        desc = getattr(item, "description", "") or name
        return JokerCard(
            joker_id=0,
            name=name,
            description=desc,
            rarity=rarity,
            cost=cost,
            sell_value=max(1, cost // 2),
        )

    def pack_select(self, card_index: int) -> ActionResult:
        """Select a card from an opened booster pack."""
        assert self.state.game_phase == GamePhase.PACK_OPEN, (
            f"Cannot select pack card in phase {self.state.game_phase}"
        )
        self._record_action("pack_select", {"card_index": card_index})
        return ActionResult(success=True, message=f"Selected card {card_index}")

    # -------------------------------------------------------------------
    # Blind selection helpers
    # -------------------------------------------------------------------

    def _skip_blind(self) -> ActionResult:
        """Skip the current blind and advance to the next one."""
        assert self.state.current_blind != BlindType.BOSS, "Cannot skip boss blind"

        skipped_blind = self.state.current_blind
        self.events.emit(EventType.BLIND_SKIPPED, state=self.state)

        if self.state.current_blind == BlindType.SMALL:
            self.state.current_blind = BlindType.BIG
        elif self.state.current_blind == BlindType.BIG:
            self.state.current_blind = BlindType.BOSS

        self._record_action("select_blind", {"action": "skip", "blind": skipped_blind.name})
        return ActionResult(
            success=True, message=f"Skipped {skipped_blind.name} blind",
        )

    def _play_blind(self) -> ActionResult:
        """Set up and begin playing the current blind."""
        self._setup_blind()
        self._deal_hand()
        self.state.game_phase = GamePhase.HAND

        self.events.emit(EventType.BLIND_SELECTED, state=self.state)
        self._record_action("select_blind", {
            "action": "play", "blind": self.state.current_blind.name,
        })
        return ActionResult(
            success=True,
            message=f"Playing {self.state.current_blind.name} blind",
        )

    # -------------------------------------------------------------------
    # Scoring and round resolution
    # -------------------------------------------------------------------

    def _handle_blind_defeated(
        self, card_indices: list[int], score: int,
    ) -> ActionResult:
        """Transition after defeating the current blind."""
        self.events.emit(EventType.BLIND_DEFEATED, state=self.state)
        self._end_round()
        self.state.game_phase = GamePhase.SHOP

        self._record_action("play_hand", {
            "card_indices": card_indices, "score": score, "blind_defeated": True,
        })
        return ActionResult(
            success=True, message="Blind defeated!", score=score, blind_defeated=True,
        )

    def _handle_game_over(
        self, card_indices: list[int], score: int,
    ) -> ActionResult:
        """Transition to game over when out of hands."""
        self.state.game_phase = GamePhase.GAME_OVER
        self.events.emit(EventType.BLIND_FAILED, state=self.state)
        self.events.emit(EventType.GAME_LOST, state=self.state)

        self._record_action("play_hand", {
            "card_indices": card_indices, "score": score, "game_over": True,
        })
        return ActionResult(
            success=True,
            message="No hands remaining. Game over!",
            score=score,
            game_over=True,
        )

    # -------------------------------------------------------------------
    # Blind and ante management
    # -------------------------------------------------------------------

    def _setup_blind(self) -> None:
        """Configure the current blind: set target score, reset hands/discards."""
        ante_idx = min(self.state.current_ante - 1, len(ANTE_BASE_SCORES) - 1)
        base_score = ANTE_BASE_SCORES[max(0, ante_idx)]

        blind_name = self.state.current_blind.name
        multiplier = BLIND_SCORE_MULTIPLIERS.get(blind_name, 2.0)

        self.state.blind_target = int(base_score * multiplier)
        self.state.current_score = 0
        self.state.hands_remaining = STARTING_HANDS
        self.state.discards_remaining = STARTING_DISCARDS
        self.state.played_cards = []

    def _advance_blind(self) -> None:
        """Advance to the next blind after exiting the shop."""
        if self.state.current_blind == BlindType.SMALL:
            self.state.current_blind = BlindType.BIG
        elif self.state.current_blind == BlindType.BIG:
            self.state.current_blind = BlindType.BOSS
        elif self.state.current_blind == BlindType.BOSS:
            self._advance_ante()

    def _advance_ante(self) -> None:
        """Move to the next ante. Check for game win at ante 8."""
        if self.state.current_ante >= 8 and not self.state.is_endless:
            self.state.game_phase = GamePhase.GAME_OVER
            self.events.emit(EventType.GAME_WON, state=self.state)
            return

        self.state.current_ante += 1
        self.state.current_blind = BlindType.SMALL
        self.events.emit(EventType.ANTE_ADVANCED, state=self.state)

    # -------------------------------------------------------------------
    # Round lifecycle
    # -------------------------------------------------------------------

    def _end_round(self) -> None:
        """Process end-of-round: money rewards, interest, cleanup."""
        blind_name = self.state.current_blind.name
        reward = BLIND_REWARDS.get(blind_name, 5)
        self.state.money += reward

        interest = min(
            self.state.money // 5,
            self.state.interest_cap,
        )
        self.state.money += int(interest * self.state.interest_rate)

        self.state.money += self.state.hands_remaining

        self.state.total_rounds_played += 1
        self.state.round_number += 1

        self.events.emit(EventType.ROUND_END, state=self.state)
        self.events.emit(
            EventType.END_OF_ROUND_MONEY,
            state=self.state,
            reward=reward,
            interest=interest,
        )

        self.state.hand = []
        self.state.discard_pile = []
        self.state.draw_pile = []
        self.state.played_cards = []

    # -------------------------------------------------------------------
    # Card management
    # -------------------------------------------------------------------

    def _deal_hand(self) -> None:
        """Rebuild draw pile from full deck if needed, then draw to hand_size."""
        if not self.state.draw_pile:
            self.state.draw_pile = list(self.state.full_deck)
            self.state.discard_pile = []
            self.state.hand = []
        self._draw_to_hand_size()

    def _draw_to_hand_size(self) -> None:
        """Draw cards from draw pile to fill hand to hand_size."""
        cards_needed = self.state.hand_size - len(self.state.hand)
        cards_to_draw = min(cards_needed, len(self.state.draw_pile))
        for _ in range(cards_to_draw):
            if self.state.draw_pile:
                self.state.hand.append(self.state.draw_pile.pop())

    def _extract_cards(self, card_indices: list[int]) -> list[Card]:
        """Remove cards at the given indices from hand and return them."""
        cards = [self.state.hand[i] for i in card_indices]
        for i in sorted(card_indices, reverse=True):
            self.state.hand.pop(i)
        return cards

    # -------------------------------------------------------------------
    # History
    # -------------------------------------------------------------------

    def _record_action(self, action_name: str, details: dict[str, Any]) -> None:
        """Add an action to the history for replay/debugging."""
        self.action_history.append({
            "action_name": action_name,
            "phase": self.state.game_phase.value,
            "ante": self.state.current_ante,
            "blind": self.state.current_blind.name,
            **details,
        })
