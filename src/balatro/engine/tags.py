"""Tag definitions and effects earned from skipping blinds.

Tags are earned when the player skips a Small or Big Blind.  Each tag
has an effect that triggers either immediately upon earning or when the
player next enters the shop.
"""

from __future__ import annotations

import random
from typing import Any

from balatro.engine.models import (
    Edition,
    GameState,
    JokerCard,
    JokerRarity,
    Voucher,
)

from pydantic import BaseModel, Field
from uuid import uuid4


class Tag(BaseModel):
    """A tag earned by skipping a blind."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    name: str
    description: str = ""
    triggered: bool = False


_TAG_HANDLERS: dict[str, Any] = {}


def _register_tag(name: str) -> Any:
    """Decorator to register a tag handler."""
    def wrapper(fn: Any) -> Any:
        _TAG_HANDLERS[name] = fn
        return fn
    return wrapper


def apply_tag(tag: Tag, state: GameState) -> None:
    """Apply a tag's effect to *state*."""
    handler = _TAG_HANDLERS.get(tag.name)
    if handler is not None:
        handler(state)
    tag.triggered = True


def make_tag(name: str) -> Tag:
    """Create a Tag by name."""
    descriptions = TAG_DESCRIPTIONS.get(name, "")
    return Tag(name=name, description=descriptions)


TAG_DESCRIPTIONS: dict[str, str] = {
    "Uncommon Tag": "Gives a free Uncommon Joker",
    "Rare Tag": "Gives a free Rare Joker",
    "Negative Tag": "Next base Joker in shop is Negative",
    "Foil Tag": "Next base Joker in shop is Foil",
    "Holographic Tag": "Next base Joker in shop is Holographic",
    "Polychrome Tag": "Next base Joker in shop is Polychrome",
    "Investment Tag": "After defeating the Boss Blind, gain $25",
    "Voucher Tag": "Adds a free Voucher to the next shop",
    "Boss Tag": "Rerolls the Boss Blind",
    "Standard Tag": "Gives a free Standard Pack",
    "Charm Tag": "Gives a free Arcana Pack",
    "Meteor Tag": "Gives a free Celestial Pack",
    "Buffoon Tag": "Gives a free Buffoon Pack",
    "Ethereal Tag": "Gives a free Spectral Pack",
    "Coupon Tag": "All items in the next shop are free",
    "Double Tag": "Doubles the next tag earned",
    "Juggle Tag": "+3 hand size for the next round",
    "D6 Tag": "Rerolls in the next shop start at $0",
    "Top-up Tag": "Fill Joker slots with Common Jokers",
    "Orbital Tag": "Upgrade most played hand by 1 level",
    "Economy Tag": "Double current money (max $40)",
}


# ======================================================================
# Immediate-trigger Tags
# ======================================================================


@_register_tag("Economy Tag")
def _tag_economy(state: GameState) -> None:
    """Double money, max $40."""
    gain = min(state.money, 40 - state.money) if state.money < 40 else 0
    gain = max(0, min(state.money, gain if gain > 0 else state.money))
    new_money = min(state.money * 2, 40)
    state.money = max(state.money, new_money)


@_register_tag("Top-up Tag")
def _tag_topup(state: GameState) -> None:
    """Fill Joker slots with Common Jokers."""
    while len(state.jokers) < state.max_joker_slots:
        state.jokers.append(JokerCard(
            joker_id=0, name="Joker", description="+4 Mult",
            rarity=JokerRarity.COMMON, cost=2,
        ))


@_register_tag("Orbital Tag")
def _tag_orbital(state: GameState) -> None:
    """Upgrade most played hand type by 1 level."""
    if state.hand_play_counts:
        best = max(state.hand_play_counts, key=state.hand_play_counts.get)  # type: ignore[arg-type]
        from balatro.engine.models import HandType
        try:
            ht = HandType[best]
        except KeyError:
            return
        if ht in state.hand_levels:
            state.hand_levels[ht].level += 1


@_register_tag("Investment Tag")
def _tag_investment(state: GameState) -> None:
    """$25 after defeating Boss Blind — recorded as pending."""
    state.pending_tags.append({"type": "investment", "amount": 25})


@_register_tag("Juggle Tag")
def _tag_juggle(state: GameState) -> None:
    """+3 hand size for the next round."""
    state.hand_size += 3


@_register_tag("D6 Tag")
def _tag_d6(state: GameState) -> None:
    """Rerolls in next shop are free."""
    state.free_rerolls += 100


@_register_tag("Double Tag")
def _tag_double(state: GameState) -> None:
    """Double the next tag earned — recorded as pending."""
    state.pending_tags.append({"type": "double_tag"})


# ======================================================================
# Shop-trigger Tags (mark for later resolution)
# ======================================================================


@_register_tag("Uncommon Tag")
def _tag_uncommon(state: GameState) -> None:
    """Free Uncommon Joker — create one if room."""
    if len(state.jokers) < state.max_joker_slots:
        state.jokers.append(JokerCard(
            joker_id=0, name="Tag Joker",
            description="From Uncommon Tag",
            rarity=JokerRarity.UNCOMMON, cost=5,
        ))


@_register_tag("Rare Tag")
def _tag_rare(state: GameState) -> None:
    """Free Rare Joker — create one if room."""
    if len(state.jokers) < state.max_joker_slots:
        state.jokers.append(JokerCard(
            joker_id=0, name="Tag Joker",
            description="From Rare Tag",
            rarity=JokerRarity.RARE, cost=8,
        ))


@_register_tag("Negative Tag")
def _tag_negative(state: GameState) -> None:
    """Next base shop Joker is Negative."""
    state.pending_tags.append({"type": "edition", "edition": "negative"})


@_register_tag("Foil Tag")
def _tag_foil(state: GameState) -> None:
    """Next base shop Joker is Foil."""
    state.pending_tags.append({"type": "edition", "edition": "foil"})


@_register_tag("Holographic Tag")
def _tag_holographic(state: GameState) -> None:
    """Next base shop Joker is Holographic."""
    state.pending_tags.append({"type": "edition", "edition": "holographic"})


@_register_tag("Polychrome Tag")
def _tag_polychrome(state: GameState) -> None:
    """Next base shop Joker is Polychrome."""
    state.pending_tags.append({"type": "edition", "edition": "polychrome"})


@_register_tag("Voucher Tag")
def _tag_voucher(state: GameState) -> None:
    """Free Voucher in next shop."""
    state.pending_tags.append({"type": "free_voucher"})


@_register_tag("Boss Tag")
def _tag_boss(state: GameState) -> None:
    """Reroll the Boss Blind."""
    state.pending_tags.append({"type": "boss_reroll"})


@_register_tag("Standard Tag")
def _tag_standard(state: GameState) -> None:
    """Free Standard Pack."""
    state.pending_tags.append({"type": "free_pack", "pack": "standard"})


@_register_tag("Charm Tag")
def _tag_charm(state: GameState) -> None:
    """Free Arcana Pack."""
    state.pending_tags.append({"type": "free_pack", "pack": "arcana"})


@_register_tag("Meteor Tag")
def _tag_meteor(state: GameState) -> None:
    """Free Celestial Pack."""
    state.pending_tags.append({"type": "free_pack", "pack": "celestial"})


@_register_tag("Buffoon Tag")
def _tag_buffoon(state: GameState) -> None:
    """Free Buffoon Pack."""
    state.pending_tags.append({"type": "free_pack", "pack": "buffoon"})


@_register_tag("Ethereal Tag")
def _tag_ethereal(state: GameState) -> None:
    """Free Spectral Pack."""
    state.pending_tags.append({"type": "free_pack", "pack": "spectral"})


@_register_tag("Coupon Tag")
def _tag_coupon(state: GameState) -> None:
    """All items in next shop are free."""
    state.pending_tags.append({"type": "coupon"})
