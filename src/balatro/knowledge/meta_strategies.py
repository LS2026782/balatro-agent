"""High-level build archetypes the agent can recognise and pursue.

Each ``BuildArchetype`` describes a coherent strategy around a core
hand type and Joker synergy package.  The strategic agent uses these
to evaluate whether the current run state aligns with a known
archetype and to guide shop decisions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from balatro.engine.models import HandType


@dataclass
class BuildArchetype:
    """A coherent strategic plan for a Balatro run."""

    name: str
    description: str
    core_hand_types: list[HandType]
    key_jokers: list[str]
    supporting_jokers: list[str]
    preferred_enhancements: list[str]
    preferred_editions: list[str]
    scaling_trajectory: str
    when_to_pivot: str


ARCHETYPES: dict[str, BuildArchetype] = {
    "flush_build": BuildArchetype(
        name="Flush Build",
        description=(
            "Centre the run around Flush and its upgrades (Flush House, "
            "Flush Five). Works best with suit-concentrated decks."
        ),
        core_hand_types=[HandType.FLUSH, HandType.FLUSH_HOUSE, HandType.FLUSH_FIVE],
        key_jokers=[
            "Greedy Joker", "Lusty Joker", "Wrathful Joker",
            "Gluttonous Joker", "The Tribe",
        ],
        supporting_jokers=[
            "Smeared Joker", "Four Fingers", "Shortcut",
            "Flower Pot", "Splash",
        ],
        preferred_enhancements=["Wild", "Steel"],
        preferred_editions=["Polychrome", "Holographic"],
        scaling_trajectory=(
            "Planet-level Flush aggressively. Each level adds +15 chips "
            "and +2 mult. By level 8, base Flush scores 145 × 12."
        ),
        when_to_pivot=(
            "If by Ante 3 you have no suit-synergy Jokers and the deck "
            "has no suit concentration, pivot to Pair build."
        ),
    ),
    "pair_build": BuildArchetype(
        name="Pair / High Card Build",
        description=(
            "Reliable and consistent. Pairs are the most common hand. "
            "Works with almost any Joker lineup."
        ),
        core_hand_types=[HandType.PAIR, HandType.TWO_PAIR, HandType.HIGH_CARD],
        key_jokers=[
            "The Duo", "Jolly Joker", "Sly Joker", "Even Steven",
            "Odd Todd", "Scholar",
        ],
        supporting_jokers=[
            "Mime", "Hack", "Dusk", "Photograph", "Hiker",
        ],
        preferred_enhancements=["Mult", "Bonus"],
        preferred_editions=["Holographic", "Foil"],
        scaling_trajectory=(
            "Pair is easy to hit every hand. Stack mult Jokers and "
            "retrigger effects. Planet-level Pair for steady base growth."
        ),
        when_to_pivot=(
            "This is the fallback archetype. Pivot away only if a clear "
            "Flush or Steel build opportunity emerges."
        ),
    ),
    "steel_baron_build": BuildArchetype(
        name="Steel / Baron Build",
        description=(
            "Convert cards to Steel and exploit held-in-hand triggers "
            "with Baron (Kings give ×1.5 each while held). Extremely "
            "strong late game."
        ),
        core_hand_types=[HandType.HIGH_CARD, HandType.PAIR],
        key_jokers=[
            "Baron", "Steel Joker", "Mime", "Blueprint",
        ],
        supporting_jokers=[
            "Sock and Buskin", "Hanging Chad", "Triboulet",
            "Shoot the Moon", "Photograph",
        ],
        preferred_enhancements=["Steel"],
        preferred_editions=["Polychrome"],
        scaling_trajectory=(
            "Each Steel card gives ×1.5 while held. With 5 Steel cards "
            "and Baron, held-in-hand multiplier compounds to ×7.6+. "
            "Blueprint copying Baron doubles the effect."
        ),
        when_to_pivot=(
            "Requires Baron or Steel Joker early. Without either by "
            "Ante 3, pivot to Pair build."
        ),
    ),
    "straight_build": BuildArchetype(
        name="Straight Build",
        description=(
            "Build around Straights, leveraging Four Fingers and "
            "Shortcut for easier formation."
        ),
        core_hand_types=[HandType.STRAIGHT, HandType.STRAIGHT_FLUSH],
        key_jokers=[
            "The Order", "Four Fingers", "Shortcut", "Hack",
        ],
        supporting_jokers=[
            "Runner", "Fibonacci", "Walkie Talkie", "Seltzer",
        ],
        preferred_enhancements=["Bonus", "Wild"],
        preferred_editions=["Foil", "Holographic"],
        scaling_trajectory=(
            "Straights have high base chips. Four Fingers makes them "
            "achievable with only 4 cards, freeing a slot. Planet-level "
            "for the +30 chips / +3 mult per level."
        ),
        when_to_pivot=(
            "If deck thinning removes key ranks or Four Fingers is not "
            "found, pivot to Flush or Pair."
        ),
    ),
    "mult_stacking": BuildArchetype(
        name="Mult Stacking",
        description=(
            "Maximise xMult through multiple multiplicative Jokers. "
            "The most powerful late-game scaling strategy."
        ),
        core_hand_types=[HandType.PAIR, HandType.FULL_HOUSE, HandType.FOUR_OF_A_KIND],
        key_jokers=[
            "Blackboard", "The Duo", "Seeing Double", "Card Sharp",
            "Campfire", "Lucky Cat", "Photograph",
        ],
        supporting_jokers=[
            "Blueprint", "Brainstorm", "Mime", "Dusk",
            "Constellation", "Hologram",
        ],
        preferred_enhancements=["Mult", "Glass"],
        preferred_editions=["Polychrome"],
        scaling_trajectory=(
            "Each additional xMult source multiplies all previous ones. "
            "Two ×2 Jokers = ×4 total; three = ×8. The exponential "
            "growth outpaces any flat-value strategy by Ante 6+."
        ),
        when_to_pivot=(
            "Works with any hand type base. If no xMult Jokers appear "
            "by Ante 4, fall back to chip-stacking."
        ),
    ),
    "chip_stacking": BuildArchetype(
        name="Chip Stacking",
        description=(
            "Maximise raw chip output through Stone cards, chip Jokers, "
            "and Foil editions. Best on Plasma Deck where chips and "
            "mult are averaged."
        ),
        core_hand_types=[HandType.HIGH_CARD, HandType.FLUSH],
        key_jokers=[
            "Stone Joker", "Stuntman", "Runner", "Square Joker",
            "Arrowhead", "Onyx Agate", "Bull",
        ],
        supporting_jokers=[
            "Hiker", "Wee Joker", "Castle", "Raised Fist",
            "Walkie Talkie",
        ],
        preferred_enhancements=["Stone", "Bonus"],
        preferred_editions=["Foil"],
        scaling_trajectory=(
            "Stone cards add +50 chips each with no rank/suit. Stone "
            "Joker gives +25 chips per Stone card. Very reliable and "
            "linear but lacks exponential growth."
        ),
        when_to_pivot=(
            "If xMult Jokers appear, transition to mult-stacking. "
            "Chip stacking alone plateaus around Ante 6."
        ),
    ),
}


def identify_archetype(joker_names: list[str]) -> str | None:
    """Return the archetype name best matching the current Joker lineup.

    Returns ``None`` if no clear archetype is identified.
    """
    best_name: str | None = None
    best_score = 0

    for arch_name, arch in ARCHETYPES.items():
        score = sum(
            2 for j in joker_names if j in arch.key_jokers
        ) + sum(
            1 for j in joker_names if j in arch.supporting_jokers
        )
        if score > best_score:
            best_score = score
            best_name = arch_name

    return best_name if best_score >= 2 else None
