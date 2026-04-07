"""Event bus for decoupled entity communication.

Provides a synchronous event bus that Jokers, enhancements, vouchers, and
boss blinds use to intercept and modify the normal execution flow.
"""

from __future__ import annotations

from collections import defaultdict
from enum import Enum
from typing import Any, Callable


class EventType(Enum):
    """All events broadcast during game execution."""

    # Scoring events
    HAND_PLAYED = "hand_played"
    CARD_SCORED = "card_scored"
    CARD_HELD_SCORED = "card_held_scored"
    HAND_SCORED = "hand_scored"
    SCORING_COMPLETE = "scoring_complete"

    # Card events
    CARD_DISCARDED = "card_discarded"
    CARD_DESTROYED = "card_destroyed"
    CARD_ADDED = "card_added"
    CARD_REMOVED = "card_removed"

    # Round events
    BLIND_SELECTED = "blind_selected"
    BLIND_DEFEATED = "blind_defeated"
    BLIND_FAILED = "blind_failed"
    BLIND_SKIPPED = "blind_skipped"

    # Shop events
    SHOP_ENTERED = "shop_entered"
    ITEM_PURCHASED = "item_purchased"
    SHOP_REROLLED = "shop_rerolled"
    SHOP_EXITED = "shop_exited"

    # Economy events
    MONEY_GAINED = "money_gained"
    MONEY_SPENT = "money_spent"
    INTEREST_CALCULATED = "interest_calculated"

    # Joker events
    JOKER_ADDED = "joker_added"
    JOKER_REMOVED = "joker_removed"
    JOKER_SOLD = "joker_sold"
    JOKER_TRIGGERED = "joker_triggered"

    # Consumable events
    CONSUMABLE_USED = "consumable_used"
    PLANET_USED = "planet_used"
    TAROT_USED = "tarot_used"
    SPECTRAL_USED = "spectral_used"

    # Game state events
    ANTE_ADVANCED = "ante_advanced"
    GAME_WON = "game_won"
    GAME_LOST = "game_lost"

    # Round timing
    ROUND_START = "round_start"
    ROUND_END = "round_end"
    END_OF_ROUND_MONEY = "end_of_round_money"


class EventBus:
    """Synchronous event bus. Listeners execute in registration order."""

    def __init__(self) -> None:
        self._listeners: dict[EventType, list[Callable[..., Any]]] = defaultdict(list)

    def subscribe(self, event_type: EventType, callback: Callable[..., Any]) -> None:
        """Register a callback for an event type."""
        self._listeners[event_type].append(callback)

    def unsubscribe(self, event_type: EventType, callback: Callable[..., Any]) -> None:
        """Remove a callback for an event type."""
        if callback in self._listeners[event_type]:
            self._listeners[event_type].remove(callback)

    def emit(self, event_type: EventType, **kwargs: Any) -> list[Any]:
        """Fire an event and collect all listener return values."""
        results: list[Any] = []
        for callback in self._listeners[event_type]:
            result = callback(**kwargs)
            if result is not None:
                results.append(result)
        return results

    def clear(self) -> None:
        """Remove all listeners."""
        self._listeners.clear()
