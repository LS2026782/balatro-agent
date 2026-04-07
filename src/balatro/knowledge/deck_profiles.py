"""Deck-specific strategic heuristics fed as context to the agent.

Every deck in Balatro changes the optimal strategy.  ``DECK_PROFILES``
encodes these differences so the agent can adapt its decision-making
based on which deck was selected for the run.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from balatro.engine.models import DeckType, HandType


@dataclass
class DeckProfile:
    """Strategic profile for a single deck type."""

    name: str
    preferred_hand_types: list[HandType]
    avoid_hand_types: list[HandType]
    economy_modifier: str  # "standard", "aggressive", "conservative", "no_interest"
    joker_priority_tags: list[str]
    key_vouchers: list[str]
    early_game_notes: str
    scaling_notes: str


DECK_PROFILES: dict[DeckType, DeckProfile] = {
    DeckType.RED: DeckProfile(
        name="Red Deck",
        preferred_hand_types=[HandType.FLUSH, HandType.FULL_HOUSE, HandType.STRAIGHT],
        avoid_hand_types=[],
        economy_modifier="standard",
        joker_priority_tags=["discard_synergy", "scaling"],
        key_vouchers=["Wasteful"],
        early_game_notes=(
            "Extra discard gives flexibility. Jokers like Mystic Summit "
            "(+15 mult at 0 discards) are excellent."
        ),
        scaling_notes=(
            "Standard scaling trajectory. Discards enable more aggressive "
            "fishing for specific cards."
        ),
    ),
    DeckType.BLUE: DeckProfile(
        name="Blue Deck",
        preferred_hand_types=[HandType.FLUSH, HandType.STRAIGHT, HandType.FULL_HOUSE],
        avoid_hand_types=[],
        economy_modifier="standard",
        joker_priority_tags=["hand_synergy", "scaling"],
        key_vouchers=["Grabber"],
        early_game_notes=(
            "Extra hand gives one more attempt per blind. Valuable early when "
            "scoring is tight. Blue Joker (+2 chips per remaining card) synergy."
        ),
        scaling_notes="Standard trajectory. Extra hand provides a safety net."),
    DeckType.YELLOW: DeckProfile(
        name="Yellow Deck",
        preferred_hand_types=[HandType.PAIR, HandType.TWO_PAIR, HandType.FULL_HOUSE],
        avoid_hand_types=[],
        economy_modifier="aggressive",
        joker_priority_tags=["economy", "scaling"],
        key_vouchers=["Seed Money"],
        early_game_notes=(
            "Extra $10 start accelerates economy. Reach interest threshold "
            "by round 2. Invest aggressively in Jokers."
        ),
        scaling_notes=(
            "Economy advantage tapers off. Convert early money into strong "
            "Joker roster and Planet upgrades."
        ),
    ),
    DeckType.GREEN: DeckProfile(
        name="Green Deck",
        preferred_hand_types=[HandType.HIGH_CARD, HandType.PAIR],
        avoid_hand_types=[],
        economy_modifier="no_interest",
        joker_priority_tags=["economy", "flat_mult"],
        key_vouchers=[],
        early_game_notes=(
            "NO INTEREST. Money comes from unused hands/discards. Play as "
            "few hands as possible per blind. Never voluntarily discard."
        ),
        scaling_notes=(
            "Must find alternative economy engines. Golden Joker and "
            "per-round money Jokers are critical."
        ),
    ),
    DeckType.BLACK: DeckProfile(
        name="Black Deck",
        preferred_hand_types=[HandType.PAIR, HandType.THREE_OF_A_KIND, HandType.FULL_HOUSE],
        avoid_hand_types=[],
        economy_modifier="standard",
        joker_priority_tags=["high_mult", "economy"],
        key_vouchers=["Grabber"],
        early_game_notes=(
            "Extra Joker slot but one fewer hand. Must score big per hand. "
            "Prioritise multiplicative Jokers to compensate for fewer hands."
        ),
        scaling_notes=(
            "The extra Joker slot is very strong mid-to-late. Fill it with "
            "an xMult Joker for exponential scaling."
        ),
    ),
    DeckType.MAGIC: DeckProfile(
        name="Magic Deck",
        preferred_hand_types=[HandType.PAIR, HandType.TWO_PAIR, HandType.FLUSH],
        avoid_hand_types=[],
        economy_modifier="standard",
        joker_priority_tags=["consumable_synergy", "scaling"],
        key_vouchers=["Crystal Ball", "Omen Globe"],
        early_game_notes=(
            "Starts with Crystal Ball voucher (+1 consumable slot) and 2 "
            "Fool cards. Use Fools to copy powerful Tarots/Planets."
        ),
        scaling_notes=(
            "Consumable advantage compounds. Extra slot means more Planets "
            "and Tarots over the run."
        ),
    ),
    DeckType.NEBULA: DeckProfile(
        name="Nebula Deck",
        preferred_hand_types=[HandType.FLUSH, HandType.STRAIGHT, HandType.FULL_HOUSE],
        avoid_hand_types=[],
        economy_modifier="standard",
        joker_priority_tags=["planet_synergy", "scaling"],
        key_vouchers=["Telescope"],
        early_game_notes=(
            "Telescope voucher gives +1 hand level on most-played type when "
            "boss is defeated. One fewer consumable slot hurts."
        ),
        scaling_notes=(
            "Focus one hand type and let Telescope auto-level it. Very "
            "strong in late game if hand levels outpace ante."
        ),
    ),
    DeckType.GHOST: DeckProfile(
        name="Ghost Deck",
        preferred_hand_types=[HandType.PAIR, HandType.FLUSH, HandType.FULL_HOUSE],
        avoid_hand_types=[],
        economy_modifier="standard",
        joker_priority_tags=["spectral_synergy", "edition"],
        key_vouchers=["Omen Globe"],
        early_game_notes=(
            "Starts with Hex Spectral (+Polychrome to random Joker). "
            "Spectral cards appear in Arcana packs."
        ),
        scaling_notes=(
            "Spectral access enables powerful deck manipulation. Seek "
            "edition-stacking strategies."
        ),
    ),
    DeckType.ABANDONED: DeckProfile(
        name="Abandoned Deck",
        preferred_hand_types=[HandType.FLUSH, HandType.STRAIGHT, HandType.FOUR_OF_A_KIND],
        avoid_hand_types=[HandType.FULL_HOUSE],
        economy_modifier="standard",
        joker_priority_tags=["number_card_synergy", "scaling"],
        key_vouchers=[],
        early_game_notes=(
            "No face cards (no J/Q/K). Baron, Photograph, Sock and Buskin, "
            "Scary Face, Smiley Face are useless. Focus on number strategies."
        ),
        scaling_notes=(
            "Deck thinning starts naturally. Flush builds strong because "
            "removing 12 cards concentrates suits."
        ),
    ),
    DeckType.CHECKERED: DeckProfile(
        name="Checkered Deck",
        preferred_hand_types=[HandType.FLUSH, HandType.FLUSH_HOUSE, HandType.FLUSH_FIVE],
        avoid_hand_types=[],
        economy_modifier="standard",
        joker_priority_tags=["flush_synergy", "suit_specific"],
        key_vouchers=[],
        early_game_notes=(
            "Only Spades and Hearts. Flushes are nearly guaranteed. "
            "Invest heavily in Flush planet upgrades. Greedy/Lusty strong."
        ),
        scaling_notes=(
            "Flush builds are the natural path. Late game, pursue Flush "
            "House or Flush Five via deck manipulation."
        ),
    ),
    DeckType.ANAGLYPH: DeckProfile(
        name="Anaglyph Deck",
        preferred_hand_types=[HandType.PAIR, HandType.FLUSH, HandType.FULL_HOUSE],
        avoid_hand_types=[],
        economy_modifier="standard",
        joker_priority_tags=["scaling", "economy"],
        key_vouchers=[],
        early_game_notes=(
            "Double Tag on boss blind defeat. Tags provide strong bonus "
            "value; never skip boss blinds."
        ),
        scaling_notes=(
            "Tag bonuses compound over the run. Particularly strong with "
            "economy or edition tags."
        ),
    ),
    DeckType.PAINTED: DeckProfile(
        name="Painted Deck",
        preferred_hand_types=[HandType.FLUSH, HandType.STRAIGHT, HandType.HIGH_CARD],
        avoid_hand_types=[],
        economy_modifier="standard",
        joker_priority_tags=["hand_size_synergy", "held_in_hand"],
        key_vouchers=["Paint Brush"],
        early_game_notes=(
            "+2 hand size but -1 Joker slot. Larger hands make Flushes and "
            "Straights easier. Steel cards and held-in-hand effects benefit."
        ),
        scaling_notes=(
            "The Joker slot deficit hurts mid-to-late. Compensate with "
            "high-quality Jokers and held-in-hand scoring."
        ),
    ),
    DeckType.PLASMA: DeckProfile(
        name="Plasma Deck",
        preferred_hand_types=[HandType.HIGH_CARD, HandType.PAIR],
        avoid_hand_types=[],
        economy_modifier="standard",
        joker_priority_tags=["flat_chips", "flat_mult"],
        key_vouchers=[],
        early_game_notes=(
            "Scoring averages chips and mult before multiplying. Raw chip "
            "generation is as valuable as mult. xMult Jokers are LESS "
            "valuable because averaging reduces their impact."
        ),
        scaling_notes=(
            "Fundamentally different optimisation. Maximise the SUM of "
            "chips + mult rather than their product."
        ),
    ),
    DeckType.ERRATIC: DeckProfile(
        name="Erratic Deck",
        preferred_hand_types=[HandType.FOUR_OF_A_KIND, HandType.FULL_HOUSE, HandType.PAIR],
        avoid_hand_types=[HandType.STRAIGHT, HandType.FLUSH],
        economy_modifier="standard",
        joker_priority_tags=["pair_synergy", "scaling"],
        key_vouchers=[],
        early_game_notes=(
            "Random ranks/suits mean Straights and Flushes are unreliable. "
            "Focus on rank-based hands. May have duplicate ranks."
        ),
        scaling_notes=(
            "Deck composition is unpredictable. Adapt strategy based on "
            "which ranks and suits are concentrated."
        ),
    ),
    DeckType.ZODIAC: DeckProfile(
        name="Zodiac Deck",
        preferred_hand_types=[HandType.FLUSH, HandType.PAIR, HandType.FULL_HOUSE],
        avoid_hand_types=[],
        economy_modifier="standard",
        joker_priority_tags=["consumable_synergy", "planet_synergy", "scaling"],
        key_vouchers=["Telescope", "Overstock", "Crystal Ball"],
        early_game_notes=(
            "Starts with 3 vouchers: Telescope, Overstock, Crystal Ball. "
            "Massive early advantage in consumables and shop access."
        ),
        scaling_notes=(
            "Voucher head-start compounds. Extra shop slot from Overstock "
            "and auto-levelling from Telescope are very strong."
        ),
    ),
}
