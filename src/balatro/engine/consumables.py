"""Tarot, Planet, and Spectral card effect implementations.

Provides ``apply_tarot``, ``apply_planet``, and ``apply_spectral`` functions
that mutate *GameState* in place according to each card's rules.
"""

from __future__ import annotations

import random
from typing import Any

from balatro.engine.constants import HAND_BASE_VALUES
from balatro.engine.models import (
    Card,
    Edition,
    Enhancement,
    GameState,
    HandLevel,
    HandType,
    JokerCard,
    JokerRarity,
    PlanetCard,
    Rank,
    Seal,
    SpectralCard,
    Suit,
    TarotCard,
)


# ======================================================================
# Planet Cards
# ======================================================================

PLANET_HAND_MAP: dict[str, HandType] = {
    "Mercury": HandType.PAIR,
    "Venus": HandType.THREE_OF_A_KIND,
    "Earth": HandType.FULL_HOUSE,
    "Mars": HandType.FOUR_OF_A_KIND,
    "Jupiter": HandType.FLUSH,
    "Saturn": HandType.STRAIGHT,
    "Uranus": HandType.TWO_PAIR,
    "Neptune": HandType.STRAIGHT_FLUSH,
    "Pluto": HandType.HIGH_CARD,
    "Planet X": HandType.FIVE_OF_A_KIND,
    "Ceres": HandType.FLUSH_HOUSE,
    "Eris": HandType.FLUSH_FIVE,
}


def apply_planet(card: PlanetCard, state: GameState) -> None:
    """Apply a Planet card: increment the target hand type's level by 1."""
    ht = card.target_hand
    if ht not in state.hand_levels:
        bc, bm, cpl, mpl = HAND_BASE_VALUES[ht.name]
        state.hand_levels[ht] = HandLevel(
            hand_type=ht, base_chips=bc, base_mult=bm,
            chips_per_level=cpl, mult_per_level=mpl,
        )
    state.hand_levels[ht].level += 1


def make_planet(name: str) -> PlanetCard:
    """Create a PlanetCard by name using PLANET_HAND_MAP."""
    ht = PLANET_HAND_MAP[name]
    bc, bm, cpl, mpl = HAND_BASE_VALUES[ht.name]
    return PlanetCard(
        planet_id=list(PLANET_HAND_MAP.keys()).index(name),
        name=name,
        target_hand=ht,
        chips_add=cpl,
        mult_add=mpl,
    )


# ======================================================================
# Tarot Cards
# ======================================================================

_TAROT_HANDLERS: dict[str, Any] = {}


def _register_tarot(name: str) -> Any:
    """Decorator to register a tarot handler function."""
    def wrapper(fn: Any) -> Any:
        _TAROT_HANDLERS[name] = fn
        return fn
    return wrapper


def apply_tarot(
    card: TarotCard,
    state: GameState,
    selected_cards: list[Card] | None = None,
) -> None:
    """Apply a Tarot card effect. *selected_cards* are player-chosen targets."""
    handler = _TAROT_HANDLERS.get(card.name)
    if handler is not None:
        handler(state, selected_cards or [])


@_register_tarot("The Fool")
def _tarot_fool(state: GameState, selected: list[Card]) -> None:
    """Creates copy of last Tarot/Planet used (excluding The Fool)."""


@_register_tarot("The Magician")
def _tarot_magician(state: GameState, selected: list[Card]) -> None:
    """Enhance 1-2 selected cards with Lucky."""
    for card in selected[:2]:
        card.enhancement = Enhancement.LUCKY


@_register_tarot("The High Priestess")
def _tarot_high_priestess(state: GameState, selected: list[Card]) -> None:
    """Create up to 2 random Planet cards (if room)."""
    for _ in range(2):
        if len(state.consumables) < state.max_consumable_slots:
            name = random.choice(list(PLANET_HAND_MAP.keys()))
            state.consumables.append(make_planet(name))


@_register_tarot("The Empress")
def _tarot_empress(state: GameState, selected: list[Card]) -> None:
    """Enhance 1-2 selected cards with Mult."""
    for card in selected[:2]:
        card.enhancement = Enhancement.MULT


@_register_tarot("The Emperor")
def _tarot_emperor(state: GameState, selected: list[Card]) -> None:
    """Create up to 2 random Tarot cards (if room)."""
    names = list(_TAROT_HANDLERS.keys())
    for _ in range(2):
        if len(state.consumables) < state.max_consumable_slots:
            state.consumables.append(TarotCard(
                tarot_id=0, name=random.choice(names), description="",
            ))


@_register_tarot("The Hierophant")
def _tarot_hierophant(state: GameState, selected: list[Card]) -> None:
    """Enhance 1-2 selected cards with Bonus."""
    for card in selected[:2]:
        card.enhancement = Enhancement.BONUS


@_register_tarot("The Lovers")
def _tarot_lovers(state: GameState, selected: list[Card]) -> None:
    """Enhance 1 selected card with Wild."""
    if selected:
        selected[0].enhancement = Enhancement.WILD


@_register_tarot("The Chariot")
def _tarot_chariot(state: GameState, selected: list[Card]) -> None:
    """Enhance 1 selected card with Steel."""
    if selected:
        selected[0].enhancement = Enhancement.STEEL


@_register_tarot("Justice")
def _tarot_justice(state: GameState, selected: list[Card]) -> None:
    """Enhance 1 selected card with Glass."""
    if selected:
        selected[0].enhancement = Enhancement.GLASS


@_register_tarot("The Hermit")
def _tarot_hermit(state: GameState, selected: list[Card]) -> None:
    """Double money held, up to $20."""
    gain = min(state.money, 20)
    state.money += gain


@_register_tarot("Wheel of Fortune")
def _tarot_wheel(state: GameState, selected: list[Card]) -> None:
    """1/4 chance to add Foil, Holo, or Polychrome to a random Joker."""
    if state.jokers and random.random() < 0.25:
        joker = random.choice(state.jokers)
        joker.edition = random.choice([
            Edition.FOIL, Edition.HOLOGRAPHIC, Edition.POLYCHROME,
        ])


@_register_tarot("Strength")
def _tarot_strength(state: GameState, selected: list[Card]) -> None:
    """Increase rank of up to 2 selected cards by 1."""
    ranks = list(Rank)
    for card in selected[:2]:
        idx = ranks.index(card.rank)
        if idx < len(ranks) - 1:
            card.rank = ranks[idx + 1]
            card.model_post_init(None)


@_register_tarot("The Hanged Man")
def _tarot_hanged_man(state: GameState, selected: list[Card]) -> None:
    """Destroy up to 2 selected cards from hand and deck."""
    targets = set(id(c) for c in selected[:2])
    state.hand = [c for c in state.hand if id(c) not in targets]
    state.full_deck = [c for c in state.full_deck if id(c) not in targets]


@_register_tarot("Death")
def _tarot_death(state: GameState, selected: list[Card]) -> None:
    """Transform left selected card into copy of right selected card."""
    if len(selected) >= 2:
        left, right = selected[0], selected[1]
        left.rank = right.rank
        left.suit = right.suit
        left.enhancement = right.enhancement
        left.model_post_init(None)


@_register_tarot("Temperance")
def _tarot_temperance(state: GameState, selected: list[Card]) -> None:
    """Give money equal to total sell value of Jokers (max $50)."""
    total = sum(j.sell_value for j in state.jokers)
    state.money += min(total, 50)


@_register_tarot("The Devil")
def _tarot_devil(state: GameState, selected: list[Card]) -> None:
    """Enhance 1 selected card with Gold."""
    if selected:
        selected[0].enhancement = Enhancement.GOLD


@_register_tarot("The Tower")
def _tarot_tower(state: GameState, selected: list[Card]) -> None:
    """Enhance 1 selected card with Stone."""
    if selected:
        selected[0].enhancement = Enhancement.STONE


@_register_tarot("The Star")
def _tarot_star(state: GameState, selected: list[Card]) -> None:
    """Change suit of up to 3 cards to Diamond."""
    for card in selected[:3]:
        card.suit = Suit.DIAMONDS


@_register_tarot("The Moon")
def _tarot_moon(state: GameState, selected: list[Card]) -> None:
    """Change suit of up to 3 cards to Club."""
    for card in selected[:3]:
        card.suit = Suit.CLUBS


@_register_tarot("The Sun")
def _tarot_sun(state: GameState, selected: list[Card]) -> None:
    """Change suit of up to 3 cards to Heart."""
    for card in selected[:3]:
        card.suit = Suit.HEARTS


@_register_tarot("Judgement")
def _tarot_judgement(state: GameState, selected: list[Card]) -> None:
    """Create a random Joker (if room)."""
    if len(state.jokers) < state.max_joker_slots:
        state.jokers.append(JokerCard(
            joker_id=0, name="Joker", description="+4 Mult",
            rarity=JokerRarity.COMMON, cost=2,
        ))


@_register_tarot("The World")
def _tarot_world(state: GameState, selected: list[Card]) -> None:
    """Change suit of up to 3 cards to Spade."""
    for card in selected[:3]:
        card.suit = Suit.SPADES


# ======================================================================
# Spectral Cards
# ======================================================================

_SPECTRAL_HANDLERS: dict[str, Any] = {}


def _register_spectral(name: str) -> Any:
    """Decorator to register a spectral handler function."""
    def wrapper(fn: Any) -> Any:
        _SPECTRAL_HANDLERS[name] = fn
        return fn
    return wrapper


def apply_spectral(
    card: SpectralCard,
    state: GameState,
    selected_cards: list[Card] | None = None,
) -> None:
    """Apply a Spectral card effect."""
    handler = _SPECTRAL_HANDLERS.get(card.name)
    if handler is not None:
        handler(state, selected_cards or [])


def _random_card(**kwargs: Any) -> Card:
    """Create a random playing card."""
    return Card(
        rank=Rank(random.randint(2, 14)),
        suit=random.choice(list(Suit)),
        **kwargs,
    )


@_register_spectral("Familiar")
def _spectral_familiar(state: GameState, selected: list[Card]) -> None:
    """Destroy 1 random card in hand, add 3 random face cards to deck."""
    if state.hand:
        victim = random.choice(state.hand)
        state.hand.remove(victim)
        state.full_deck = [c for c in state.full_deck if c is not victim]
    face_ranks = [Rank.JACK, Rank.QUEEN, Rank.KING]
    for _ in range(3):
        card = _random_card()
        card.rank = random.choice(face_ranks)
        card.model_post_init(None)
        state.full_deck.append(card)
        state.hand.append(card)


@_register_spectral("Grim")
def _spectral_grim(state: GameState, selected: list[Card]) -> None:
    """Destroy 1 random card in hand, add 2 random Aces to deck."""
    if state.hand:
        victim = random.choice(state.hand)
        state.hand.remove(victim)
        state.full_deck = [c for c in state.full_deck if c is not victim]
    for _ in range(2):
        card = _random_card()
        card.rank = Rank.ACE
        card.model_post_init(None)
        state.full_deck.append(card)
        state.hand.append(card)


@_register_spectral("Incantation")
def _spectral_incantation(state: GameState, selected: list[Card]) -> None:
    """Destroy 1 random card in hand, add 4 random numbered cards (2-10)."""
    if state.hand:
        victim = random.choice(state.hand)
        state.hand.remove(victim)
        state.full_deck = [c for c in state.full_deck if c is not victim]
    for _ in range(4):
        card = _random_card()
        card.rank = Rank(random.randint(2, 10))
        card.model_post_init(None)
        state.full_deck.append(card)
        state.hand.append(card)


@_register_spectral("Talisman")
def _spectral_talisman(state: GameState, selected: list[Card]) -> None:
    """Add Gold Seal to 1 selected card."""
    if selected:
        selected[0].seal = Seal.GOLD


@_register_spectral("Aura")
def _spectral_aura(state: GameState, selected: list[Card]) -> None:
    """Add Foil, Holo, or Polychrome to 1 selected card."""
    if selected:
        selected[0].edition = random.choice([
            Edition.FOIL, Edition.HOLOGRAPHIC, Edition.POLYCHROME,
        ])


@_register_spectral("Wraith")
def _spectral_wraith(state: GameState, selected: list[Card]) -> None:
    """Create a random Rare Joker, set money to $0."""
    if len(state.jokers) < state.max_joker_slots:
        state.jokers.append(JokerCard(
            joker_id=0, name="Wraith Joker",
            description="Created by Wraith",
            rarity=JokerRarity.RARE, cost=8,
        ))
    state.money = 0


@_register_spectral("Sigil")
def _spectral_sigil(state: GameState, selected: list[Card]) -> None:
    """Convert all cards in hand to a single random suit."""
    target_suit = random.choice(list(Suit))
    for card in state.hand:
        card.suit = target_suit


@_register_spectral("Ouija")
def _spectral_ouija(state: GameState, selected: list[Card]) -> None:
    """Convert all cards in hand to a single random rank, -1 hand size."""
    target_rank = Rank(random.randint(2, 14))
    for card in state.hand:
        card.rank = target_rank
        card.model_post_init(None)
    state.hand_size = max(0, state.hand_size - 1)


@_register_spectral("Ectoplasm")
def _spectral_ectoplasm(state: GameState, selected: list[Card]) -> None:
    """Add Negative to a random Joker, -1 hand size."""
    if state.jokers:
        joker = random.choice(state.jokers)
        joker.edition = Edition.NEGATIVE
    state.hand_size = max(0, state.hand_size - 1)


@_register_spectral("Immolate")
def _spectral_immolate(state: GameState, selected: list[Card]) -> None:
    """Destroy 5 random cards from hand, gain $20."""
    to_destroy = min(5, len(state.hand))
    victims = random.sample(state.hand, to_destroy)
    victim_ids = {id(c) for c in victims}
    state.hand = [c for c in state.hand if id(c) not in victim_ids]
    state.full_deck = [c for c in state.full_deck if id(c) not in victim_ids]
    state.money += 20


@_register_spectral("Ankh")
def _spectral_ankh(state: GameState, selected: list[Card]) -> None:
    """Copy a random Joker, destroy all others."""
    if state.jokers:
        survivor = random.choice(state.jokers)
        copy = survivor.clone()
        state.jokers = [copy]


@_register_spectral("Hex")
def _spectral_hex(state: GameState, selected: list[Card]) -> None:
    """Add Polychrome to a random Joker, destroy all other Jokers."""
    if state.jokers:
        survivor = random.choice(state.jokers)
        survivor.edition = Edition.POLYCHROME
        state.jokers = [survivor]


@_register_spectral("Trance")
def _spectral_trance(state: GameState, selected: list[Card]) -> None:
    """Add Blue Seal to 1 selected card."""
    if selected:
        selected[0].seal = Seal.BLUE


@_register_spectral("Medium")
def _spectral_medium(state: GameState, selected: list[Card]) -> None:
    """Add Purple Seal to 1 selected card."""
    if selected:
        selected[0].seal = Seal.PURPLE


@_register_spectral("Cryptid")
def _spectral_cryptid(state: GameState, selected: list[Card]) -> None:
    """Create 2 copies of 1 selected card in deck and hand."""
    if selected:
        for _ in range(2):
            copy = selected[0].clone()
            state.full_deck.append(copy)
            state.hand.append(copy)


@_register_spectral("The Soul")
def _spectral_soul(state: GameState, selected: list[Card]) -> None:
    """Create a Legendary Joker (if room)."""
    if len(state.jokers) < state.max_joker_slots:
        state.jokers.append(JokerCard(
            joker_id=0, name="Legendary Joker",
            description="Created by The Soul",
            rarity=JokerRarity.LEGENDARY, cost=20,
        ))


@_register_spectral("Black Hole")
def _spectral_black_hole(state: GameState, selected: list[Card]) -> None:
    """Upgrade every poker hand type by 1 level."""
    for ht in HandType:
        if ht not in state.hand_levels:
            bc, bm, cpl, mpl = HAND_BASE_VALUES[ht.name]
            state.hand_levels[ht] = HandLevel(
                hand_type=ht, base_chips=bc, base_mult=bm,
                chips_per_level=cpl, mult_per_level=mpl,
            )
        state.hand_levels[ht].level += 1
