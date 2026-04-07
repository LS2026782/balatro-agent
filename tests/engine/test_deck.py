"""Tests for Phase 7: Deck construction and modifiers for all 15 deck types."""

from __future__ import annotations

import pytest

from balatro.engine.constants import HAND_BASE_VALUES
from balatro.engine.deck import DeckBuilder, DeckModifiers, apply_modifiers
from balatro.engine.models import (
    Card,
    DeckType,
    GameState,
    HandLevel,
    HandType,
    Rank,
    Suit,
)
from balatro.engine.rng import SeededRNG
from balatro.engine.vouchers import has_voucher


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _state(**kwargs: object) -> GameState:
    levels: dict[HandType, HandLevel] = {}
    for ht in HandType:
        bc, bm, cpl, mpl = HAND_BASE_VALUES[ht.name]
        levels[ht] = HandLevel(
            hand_type=ht, base_chips=bc, base_mult=bm,
            chips_per_level=cpl, mult_per_level=mpl,
        )
    return GameState(deck_type=DeckType.RED, hand_levels=levels, **kwargs)  # type: ignore[arg-type]


def _build(deck_type: DeckType, seed: int = 42) -> tuple[list[Card], DeckModifiers, GameState]:
    """Build a deck and apply its modifiers to a fresh state."""
    builder = DeckBuilder()
    rng = SeededRNG(seed) if deck_type == DeckType.ERRATIC else None
    cards, mods = builder.build_deck(deck_type, rng=rng)
    state = GameState(deck_type=deck_type, hand_levels={})
    for ht in HandType:
        bc, bm, cpl, mpl = HAND_BASE_VALUES[ht.name]
        state.hand_levels[ht] = HandLevel(
            hand_type=ht, base_chips=bc, base_mult=bm,
            chips_per_level=cpl, mult_per_level=mpl,
        )
    state.full_deck = list(cards)
    apply_modifiers(mods, state)
    return cards, mods, state


# ===========================================================================
# Card count and modifier tests for each deck
# ===========================================================================


class TestRedDeck:
    def test_card_count(self) -> None:
        cards, mods, state = _build(DeckType.RED)
        assert len(cards) == 52

    def test_extra_discard(self) -> None:
        _, mods, state = _build(DeckType.RED)
        assert mods.extra_discards == 1
        assert state.discards_remaining == 4  # 3 + 1


class TestBlueDeck:
    def test_card_count(self) -> None:
        cards, _, _ = _build(DeckType.BLUE)
        assert len(cards) == 52

    def test_extra_hand(self) -> None:
        _, mods, state = _build(DeckType.BLUE)
        assert mods.extra_hands == 1
        assert state.hands_remaining == 5  # 4 + 1


class TestYellowDeck:
    def test_card_count(self) -> None:
        cards, _, _ = _build(DeckType.YELLOW)
        assert len(cards) == 52

    def test_extra_money(self) -> None:
        _, mods, state = _build(DeckType.YELLOW)
        assert mods.extra_money == 10
        assert state.money == 14  # 4 + 10


class TestGreenDeck:
    def test_card_count(self) -> None:
        cards, _, _ = _build(DeckType.GREEN)
        assert len(cards) == 52

    def test_no_interest(self) -> None:
        _, mods, _ = _build(DeckType.GREEN)
        assert mods.no_interest is True

    def test_money_per_remaining_hand(self) -> None:
        _, mods, _ = _build(DeckType.GREEN)
        assert mods.money_per_remaining_hand == 1

    def test_money_loss_per_discard(self) -> None:
        _, mods, _ = _build(DeckType.GREEN)
        assert mods.money_loss_per_discard_used == 1


class TestBlackDeck:
    def test_card_count(self) -> None:
        cards, _, _ = _build(DeckType.BLACK)
        assert len(cards) == 52

    def test_extra_joker_slot(self) -> None:
        _, mods, state = _build(DeckType.BLACK)
        assert mods.extra_joker_slots == 1
        assert state.max_joker_slots == 6  # 5 + 1

    def test_fewer_hands(self) -> None:
        _, mods, state = _build(DeckType.BLACK)
        assert mods.fewer_hands == 1
        assert state.hands_remaining == 3  # 4 - 1


class TestMagicDeck:
    def test_card_count(self) -> None:
        cards, _, _ = _build(DeckType.MAGIC)
        assert len(cards) == 52

    def test_crystal_ball_voucher(self) -> None:
        _, mods, state = _build(DeckType.MAGIC)
        assert mods.starting_voucher == "Crystal Ball"
        assert has_voucher(state, "Crystal Ball")
        assert state.max_consumable_slots == 3  # 2 + 1

    def test_two_fool_tarots(self) -> None:
        _, mods, state = _build(DeckType.MAGIC)
        assert len(mods.starting_consumables) == 2
        fools = [c for c in state.consumables if c.name == "The Fool"]
        assert len(fools) == 2


class TestNebulaDeck:
    def test_card_count(self) -> None:
        cards, _, _ = _build(DeckType.NEBULA)
        assert len(cards) == 52

    def test_telescope_voucher(self) -> None:
        _, mods, state = _build(DeckType.NEBULA)
        assert mods.starting_voucher == "Telescope"
        assert has_voucher(state, "Telescope")

    def test_fewer_consumable_slots(self) -> None:
        _, mods, state = _build(DeckType.NEBULA)
        assert mods.fewer_consumable_slots == 1
        assert state.max_consumable_slots == 1  # 2 - 1


class TestGhostDeck:
    def test_card_count(self) -> None:
        cards, _, _ = _build(DeckType.GHOST)
        assert len(cards) == 52

    def test_spectral_in_arcana(self) -> None:
        _, mods, _ = _build(DeckType.GHOST)
        assert mods.spectral_cards_in_arcana is True

    def test_hex_spectral(self) -> None:
        _, mods, state = _build(DeckType.GHOST)
        assert mods.starting_consumable == ("Hex", "Spectral")
        assert any(c.name == "Hex" for c in state.consumables)


class TestAbandonedDeck:
    def test_card_count(self) -> None:
        cards, _, _ = _build(DeckType.ABANDONED)
        assert len(cards) == 40

    def test_no_face_cards(self) -> None:
        cards, _, _ = _build(DeckType.ABANDONED)
        face_ranks = {Rank.JACK, Rank.QUEEN, Rank.KING}
        for card in cards:
            assert card.rank not in face_ranks, (
                f"Found face card {card.rank} in Abandoned deck"
            )

    def test_has_aces_and_numbers(self) -> None:
        cards, _, _ = _build(DeckType.ABANDONED)
        ranks = {c.rank for c in cards}
        assert Rank.ACE in ranks
        assert Rank.TWO in ranks
        assert Rank.TEN in ranks


class TestCheckeredDeck:
    def test_card_count(self) -> None:
        cards, _, _ = _build(DeckType.CHECKERED)
        assert len(cards) == 52

    def test_only_spades_and_hearts(self) -> None:
        cards, _, _ = _build(DeckType.CHECKERED)
        suits = {c.suit for c in cards}
        assert suits == {Suit.SPADES, Suit.HEARTS}

    def test_two_copies_per_rank_per_suit(self) -> None:
        cards, _, _ = _build(DeckType.CHECKERED)
        from collections import Counter
        counter: Counter[tuple[Rank, Suit]] = Counter()
        for c in cards:
            counter[(c.rank, c.suit)] += 1
        for rank in Rank:
            assert counter[(rank, Suit.SPADES)] == 2
            assert counter[(rank, Suit.HEARTS)] == 2


class TestAnaglyphDeck:
    def test_card_count(self) -> None:
        cards, _, _ = _build(DeckType.ANAGLYPH)
        assert len(cards) == 52

    def test_double_tag_on_boss(self) -> None:
        _, mods, _ = _build(DeckType.ANAGLYPH)
        assert mods.double_tag_on_boss is True


class TestPaintedDeck:
    def test_card_count(self) -> None:
        cards, _, _ = _build(DeckType.PAINTED)
        assert len(cards) == 52

    def test_extra_hand_size(self) -> None:
        _, mods, state = _build(DeckType.PAINTED)
        assert mods.extra_hand_size == 2
        assert state.hand_size == 10  # 8 + 2

    def test_fewer_joker_slots(self) -> None:
        _, mods, state = _build(DeckType.PAINTED)
        assert mods.fewer_joker_slots == 1
        assert state.max_joker_slots == 4  # 5 - 1


class TestPlasmaDeck:
    def test_card_count(self) -> None:
        cards, _, _ = _build(DeckType.PLASMA)
        assert len(cards) == 52

    def test_plasma_scoring(self) -> None:
        _, mods, _ = _build(DeckType.PLASMA)
        assert mods.plasma_scoring is True

    def test_ante_scaling(self) -> None:
        _, mods, _ = _build(DeckType.PLASMA)
        assert mods.ante_scaling_x2 is True


class TestErraticDeck:
    def test_card_count(self) -> None:
        cards, _, _ = _build(DeckType.ERRATIC)
        assert len(cards) == 52

    def test_same_seed_same_deck(self) -> None:
        builder = DeckBuilder()
        cards1, _ = builder.build_deck(DeckType.ERRATIC, rng=SeededRNG(999))
        cards2, _ = builder.build_deck(DeckType.ERRATIC, rng=SeededRNG(999))
        for c1, c2 in zip(cards1, cards2):
            assert c1.rank == c2.rank
            assert c1.suit == c2.suit

    def test_different_seed_different_deck(self) -> None:
        builder = DeckBuilder()
        cards1, _ = builder.build_deck(DeckType.ERRATIC, rng=SeededRNG(111))
        cards2, _ = builder.build_deck(DeckType.ERRATIC, rng=SeededRNG(222))
        ranks1 = [(c.rank, c.suit) for c in cards1]
        ranks2 = [(c.rank, c.suit) for c in cards2]
        assert ranks1 != ranks2

    def test_randomized_content(self) -> None:
        cards, _, _ = _build(DeckType.ERRATIC)
        suits = {c.suit for c in cards}
        assert len(suits) >= 2  # very unlikely to be single suit


class TestZodiacDeck:
    def test_card_count(self) -> None:
        cards, _, _ = _build(DeckType.ZODIAC)
        assert len(cards) == 52

    def test_three_starting_vouchers(self) -> None:
        _, mods, state = _build(DeckType.ZODIAC)
        assert set(mods.starting_vouchers) == {
            "Telescope", "Overstock", "Crystal Ball",
        }
        assert has_voucher(state, "Telescope")
        assert has_voucher(state, "Overstock")
        assert has_voucher(state, "Crystal Ball")

    def test_crystal_ball_adds_slot(self) -> None:
        _, _, state = _build(DeckType.ZODIAC)
        assert state.max_consumable_slots == 3  # 2 + 1 from Crystal Ball


# ===========================================================================
# Cross-deck integration
# ===========================================================================


class TestAllDecks:
    """Every deck type builds without error and returns valid cards."""

    @pytest.mark.parametrize("deck_type", list(DeckType))
    def test_build_succeeds(self, deck_type: DeckType) -> None:
        cards, mods, state = _build(deck_type)
        assert len(cards) >= 40
        assert len(cards) <= 52
        assert isinstance(mods, DeckModifiers)

    @pytest.mark.parametrize("deck_type", list(DeckType))
    def test_all_cards_valid(self, deck_type: DeckType) -> None:
        cards, _, _ = _build(deck_type)
        for card in cards:
            assert isinstance(card, Card)
            assert isinstance(card.rank, Rank)
            assert isinstance(card.suit, Suit)
