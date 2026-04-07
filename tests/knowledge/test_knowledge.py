"""Tests for Phase 11: Knowledge Base and Heuristic Priors."""

from __future__ import annotations

import pytest

from balatro.engine.constants import HAND_BASE_VALUES
from balatro.engine.models import DeckType, GameState, HandLevel, HandType


# =====================================================================
# Joker Tiers
# =====================================================================


class TestJokerTiers:
    def test_all_150_jokers_have_scores(self) -> None:
        import balatro.engine.jokers  # noqa: F401 — trigger registration
        from balatro.engine.joker_registry import JOKER_HANDLERS
        from balatro.knowledge.joker_tiers import JOKER_TIER_SCORES

        missing = []
        for name in sorted(JOKER_HANDLERS.keys()):
            if name not in JOKER_TIER_SCORES:
                missing.append(name)
        assert missing == [], f"Missing tier scores: {missing}"

    def test_scores_in_valid_range(self) -> None:
        from balatro.knowledge.joker_tiers import JOKER_TIER_SCORES

        for name, score in JOKER_TIER_SCORES.items():
            assert 1.0 <= score <= 10.0, (
                f"{name} has out-of-range score {score}"
            )

    def test_s_tier_jokers(self) -> None:
        from balatro.knowledge.joker_tiers import JOKER_TIER_SCORES

        s_tier = [n for n, s in JOKER_TIER_SCORES.items() if s >= 8.5]
        assert "Blueprint" in s_tier
        assert "Brainstorm" in s_tier
        assert "Perkeo" in s_tier

    def test_get_joker_tier_score(self) -> None:
        from balatro.knowledge.joker_tiers import get_joker_tier_score

        assert get_joker_tier_score("Blueprint") == 10.0
        assert get_joker_tier_score("Joker") == 3.0
        assert get_joker_tier_score("NonexistentJoker") == 3.0

    def test_is_multiplicative_joker(self) -> None:
        from balatro.knowledge.joker_tiers import is_multiplicative_joker

        assert is_multiplicative_joker("Blackboard") is True
        assert is_multiplicative_joker("The Duo") is True
        assert is_multiplicative_joker("Joker") is False

    def test_multiplicative_jokers_all_have_scores(self) -> None:
        from balatro.knowledge.joker_tiers import (
            JOKER_TIER_SCORES,
            MULTIPLICATIVE_JOKERS,
        )

        for name in MULTIPLICATIVE_JOKERS:
            assert name in JOKER_TIER_SCORES, (
                f"Multiplicative Joker {name} has no tier score"
            )

    def test_multiplicative_jokers_are_high_tier(self) -> None:
        from balatro.knowledge.joker_tiers import (
            JOKER_TIER_SCORES,
            MULTIPLICATIVE_JOKERS,
        )

        for name in MULTIPLICATIVE_JOKERS:
            score = JOKER_TIER_SCORES[name]
            assert score >= 5.0, (
                f"Multiplicative Joker {name} has suspiciously low "
                f"tier score {score}"
            )


# =====================================================================
# Economy Rules
# =====================================================================


def _state(**kw: object) -> GameState:
    levels: dict[HandType, HandLevel] = {}
    for ht in HandType:
        bc, bm, cpl, mpl = HAND_BASE_VALUES[ht.name]
        levels[ht] = HandLevel(
            hand_type=ht, base_chips=bc, base_mult=bm,
            chips_per_level=cpl, mult_per_level=mpl,
        )
    return GameState(deck_type=DeckType.RED, hand_levels=levels, **kw)  # type: ignore[arg-type]


class TestEconomyRules:
    def test_benchmarks_present(self) -> None:
        from balatro.knowledge.economy_rules import ECONOMY_BENCHMARKS

        assert "ante_1_target_money" in ECONOMY_BENCHMARKS
        assert "interest_threshold_base" in ECONOMY_BENCHMARKS
        assert "interest_threshold_seed_money" in ECONOMY_BENCHMARKS
        assert "max_spend_per_shop_early" in ECONOMY_BENCHMARKS
        assert "reroll_budget_early" in ECONOMY_BENCHMARKS

    def test_benchmarks_values(self) -> None:
        from balatro.knowledge.economy_rules import ECONOMY_BENCHMARKS

        assert ECONOMY_BENCHMARKS["ante_1_target_money"] == 10
        assert ECONOMY_BENCHMARKS["interest_threshold_base"] == 25
        assert ECONOMY_BENCHMARKS["interest_threshold_seed_money"] == 50
        assert ECONOMY_BENCHMARKS["interest_threshold_money_tree"] == 100

    def test_get_interest_threshold_default(self) -> None:
        from balatro.knowledge.economy_rules import get_interest_threshold

        s = _state()
        threshold = get_interest_threshold(s)
        assert threshold == 25  # interest_cap=5, so 5*5=25

    def test_get_interest_threshold_seed_money(self) -> None:
        from balatro.knowledge.economy_rules import get_interest_threshold

        s = _state(interest_cap=10)  # Seed Money doubles cap to 10
        threshold = get_interest_threshold(s)
        assert threshold == 50  # 10*5 = 50

    def test_should_break_never_for_low_tier(self) -> None:
        from balatro.knowledge.economy_rules import should_break_threshold

        assert should_break_threshold(3.0, 30, 3, 25) is False
        assert should_break_threshold(4.9, 50, 7, 25) is False

    def test_should_break_always_for_s_tier(self) -> None:
        from balatro.knowledge.economy_rules import should_break_threshold

        assert should_break_threshold(9.0, 5, 1, 25) is True
        assert should_break_threshold(10.0, 0, 1, 25) is True

    def test_should_break_early_conservative(self) -> None:
        from balatro.knowledge.economy_rules import should_break_threshold

        assert should_break_threshold(6.0, 30, 2, 25) is False

    def test_should_break_late_a_tier(self) -> None:
        from balatro.knowledge.economy_rules import should_break_threshold

        assert should_break_threshold(7.5, 20, 6, 25) is True

    def test_should_break_late_too_expensive(self) -> None:
        from balatro.knowledge.economy_rules import should_break_threshold

        assert should_break_threshold(7.0, 10, 6, 25) is False


# =====================================================================
# Deck Profiles
# =====================================================================


class TestDeckProfiles:
    def test_all_15_decks_have_profiles(self) -> None:
        from balatro.knowledge.deck_profiles import DECK_PROFILES

        for dt in DeckType:
            assert dt in DECK_PROFILES, f"Missing profile for {dt.name}"
        assert len(DECK_PROFILES) == 15

    def test_profile_fields_populated(self) -> None:
        from balatro.knowledge.deck_profiles import DECK_PROFILES

        for dt, profile in DECK_PROFILES.items():
            assert profile.name != "", f"{dt.name} has empty name"
            assert len(profile.preferred_hand_types) >= 1, (
                f"{dt.name} has no preferred hand types"
            )
            assert profile.economy_modifier in (
                "standard", "aggressive", "conservative", "no_interest",
            ), f"{dt.name} has invalid economy_modifier"
            assert profile.early_game_notes != ""
            assert profile.scaling_notes != ""

    def test_green_deck_no_interest(self) -> None:
        from balatro.knowledge.deck_profiles import DECK_PROFILES

        green = DECK_PROFILES[DeckType.GREEN]
        assert green.economy_modifier == "no_interest"

    def test_abandoned_avoids_full_house(self) -> None:
        from balatro.knowledge.deck_profiles import DECK_PROFILES

        abandoned = DECK_PROFILES[DeckType.ABANDONED]
        assert HandType.FULL_HOUSE in abandoned.avoid_hand_types

    def test_checkered_prefers_flush(self) -> None:
        from balatro.knowledge.deck_profiles import DECK_PROFILES

        checkered = DECK_PROFILES[DeckType.CHECKERED]
        assert HandType.FLUSH in checkered.preferred_hand_types

    def test_plasma_prefers_flat(self) -> None:
        from balatro.knowledge.deck_profiles import DECK_PROFILES

        plasma = DECK_PROFILES[DeckType.PLASMA]
        assert "flat_chips" in plasma.joker_priority_tags


# =====================================================================
# Hand Scaling
# =====================================================================


class TestHandScaling:
    def test_level_1_matches_constants(self) -> None:
        from balatro.knowledge.hand_scaling import compute_hand_value_at_level

        for ht in HandType:
            chips, mult = compute_hand_value_at_level(ht, 1)
            base_chips, base_mult, _, _ = HAND_BASE_VALUES[ht.name]
            assert chips == base_chips, (
                f"{ht.name} chips at level 1: {chips} != {base_chips}"
            )
            assert mult == base_mult, (
                f"{ht.name} mult at level 1: {mult} != {base_mult}"
            )

    def test_level_2_adds_per_level(self) -> None:
        from balatro.knowledge.hand_scaling import compute_hand_value_at_level

        for ht in HandType:
            chips1, mult1 = compute_hand_value_at_level(ht, 1)
            chips2, mult2 = compute_hand_value_at_level(ht, 2)
            _, _, cpl, mpl = HAND_BASE_VALUES[ht.name]
            assert chips2 == chips1 + cpl
            assert mult2 == mult1 + mpl

    def test_level_10(self) -> None:
        from balatro.knowledge.hand_scaling import compute_hand_value_at_level

        chips, mult = compute_hand_value_at_level(HandType.PAIR, 10)
        bc, bm, cpl, mpl = HAND_BASE_VALUES["PAIR"]
        assert chips == bc + 9 * cpl
        assert mult == bm + 9 * mpl

    def test_recommended_levels_present(self) -> None:
        from balatro.knowledge.hand_scaling import RECOMMENDED_HAND_LEVELS

        for ante in range(1, 9):
            assert ante in RECOMMENDED_HAND_LEVELS

    def test_recommended_levels_increase(self) -> None:
        from balatro.knowledge.hand_scaling import RECOMMENDED_HAND_LEVELS

        prev = 0
        for ante in range(1, 9):
            level = RECOMMENDED_HAND_LEVELS[ante]
            assert level >= prev, (
                f"Level for ante {ante} ({level}) < previous ({prev})"
            )
            prev = level

    def test_get_recommended_level(self) -> None:
        from balatro.knowledge.hand_scaling import get_recommended_level

        assert get_recommended_level(1) == 1
        assert get_recommended_level(8) == 12
        assert get_recommended_level(99) == 12  # beyond ante 8


# =====================================================================
# Meta Strategies
# =====================================================================


class TestMetaStrategies:
    def test_all_archetypes_present(self) -> None:
        from balatro.knowledge.meta_strategies import ARCHETYPES

        expected = {
            "flush_build", "pair_build", "steel_baron_build",
            "straight_build", "mult_stacking", "chip_stacking",
        }
        assert set(ARCHETYPES.keys()) == expected

    def test_archetype_fields_populated(self) -> None:
        from balatro.knowledge.meta_strategies import ARCHETYPES

        for name, arch in ARCHETYPES.items():
            assert arch.name != "", f"{name} has empty name"
            assert len(arch.core_hand_types) >= 1
            assert len(arch.key_jokers) >= 2
            assert arch.scaling_trajectory != ""
            assert arch.when_to_pivot != ""

    def test_identify_archetype_flush(self) -> None:
        from balatro.knowledge.meta_strategies import identify_archetype

        result = identify_archetype(["Greedy Joker", "The Tribe"])
        assert result == "flush_build"

    def test_identify_archetype_steel(self) -> None:
        from balatro.knowledge.meta_strategies import identify_archetype

        result = identify_archetype(["Baron", "Steel Joker", "Mime"])
        assert result == "steel_baron_build"

    def test_identify_archetype_none(self) -> None:
        from balatro.knowledge.meta_strategies import identify_archetype

        result = identify_archetype(["Joker", "Ice Cream"])
        assert result is None

    def test_identify_archetype_mult_stacking(self) -> None:
        from balatro.knowledge.meta_strategies import identify_archetype

        result = identify_archetype(["Blackboard", "Card Sharp", "Campfire"])
        assert result == "mult_stacking"
