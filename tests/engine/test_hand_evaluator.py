"""Tests for poker hand identification and evaluation.

Validates all 13 hand types, Wild/Stone card handling, Four Fingers,
Shortcut, Smeared Joker, scoring vs non-scoring card classification,
and ace wrapping rules for straights.
"""

from __future__ import annotations

import pytest

from balatro.engine.hand_evaluator import HandEvaluation, evaluate_hand
from balatro.engine.models import Card, Enhancement, HandType, Rank, Suit


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _c(rank: Rank, suit: Suit, **kwargs: object) -> Card:
    """Shorthand card constructor."""
    return Card(rank=rank, suit=suit, **kwargs)  # type: ignore[arg-type]


S, H, C, D = Suit.SPADES, Suit.HEARTS, Suit.CLUBS, Suit.DIAMONDS


# ===========================================================================
# All 13 hand types
# ===========================================================================


class TestHandTypes:
    """Evaluate each of the 13 hand types."""

    def test_high_card(self) -> None:
        cards = [_c(Rank.ACE, S)]
        ev = evaluate_hand(cards)
        assert ev.hand_type == HandType.HIGH_CARD
        assert len(ev.scoring_cards) == 1
        assert ev.scoring_cards[0].rank == Rank.ACE

    def test_high_card_picks_highest(self) -> None:
        cards = [_c(Rank.THREE, S), _c(Rank.KING, H)]
        ev = evaluate_hand(cards)
        assert ev.hand_type == HandType.HIGH_CARD
        assert ev.scoring_cards[0].rank == Rank.KING

    def test_pair(self) -> None:
        cards = [_c(Rank.TEN, S), _c(Rank.TEN, H)]
        ev = evaluate_hand(cards)
        assert ev.hand_type == HandType.PAIR
        assert len(ev.scoring_cards) == 2

    def test_two_pair(self) -> None:
        cards = [
            _c(Rank.FIVE, S), _c(Rank.FIVE, H),
            _c(Rank.KING, C), _c(Rank.KING, D),
            _c(Rank.TWO, S),
        ]
        ev = evaluate_hand(cards)
        assert ev.hand_type == HandType.TWO_PAIR
        assert len(ev.scoring_cards) == 4
        assert len(ev.non_scoring_cards) == 1

    def test_three_of_a_kind(self) -> None:
        cards = [_c(Rank.SEVEN, S), _c(Rank.SEVEN, H), _c(Rank.SEVEN, C)]
        ev = evaluate_hand(cards)
        assert ev.hand_type == HandType.THREE_OF_A_KIND
        assert len(ev.scoring_cards) == 3

    def test_straight(self) -> None:
        cards = [
            _c(Rank.FIVE, S), _c(Rank.SIX, H), _c(Rank.SEVEN, C),
            _c(Rank.EIGHT, D), _c(Rank.NINE, S),
        ]
        ev = evaluate_hand(cards)
        assert ev.hand_type == HandType.STRAIGHT
        assert len(ev.scoring_cards) == 5

    def test_flush(self) -> None:
        cards = [
            _c(Rank.TWO, S), _c(Rank.FOUR, S), _c(Rank.SIX, S),
            _c(Rank.EIGHT, S), _c(Rank.KING, S),
        ]
        ev = evaluate_hand(cards)
        assert ev.hand_type == HandType.FLUSH
        assert len(ev.scoring_cards) == 5

    def test_full_house(self) -> None:
        cards = [
            _c(Rank.KING, S), _c(Rank.KING, H), _c(Rank.KING, C),
            _c(Rank.FIVE, D), _c(Rank.FIVE, S),
        ]
        ev = evaluate_hand(cards)
        assert ev.hand_type == HandType.FULL_HOUSE
        assert len(ev.scoring_cards) == 5

    def test_four_of_a_kind(self) -> None:
        cards = [
            _c(Rank.JACK, S), _c(Rank.JACK, H), _c(Rank.JACK, C),
            _c(Rank.JACK, D), _c(Rank.TWO, S),
        ]
        ev = evaluate_hand(cards)
        assert ev.hand_type == HandType.FOUR_OF_A_KIND
        assert len(ev.scoring_cards) == 4
        assert len(ev.non_scoring_cards) == 1

    def test_four_of_a_kind_without_kicker(self) -> None:
        cards = [
            _c(Rank.NINE, S), _c(Rank.NINE, H),
            _c(Rank.NINE, C), _c(Rank.NINE, D),
        ]
        ev = evaluate_hand(cards)
        assert ev.hand_type == HandType.FOUR_OF_A_KIND
        assert len(ev.scoring_cards) == 4

    def test_straight_flush(self) -> None:
        cards = [
            _c(Rank.FIVE, H), _c(Rank.SIX, H), _c(Rank.SEVEN, H),
            _c(Rank.EIGHT, H), _c(Rank.NINE, H),
        ]
        ev = evaluate_hand(cards)
        assert ev.hand_type == HandType.STRAIGHT_FLUSH
        assert len(ev.scoring_cards) == 5

    def test_royal_flush(self) -> None:
        cards = [
            _c(Rank.TEN, D), _c(Rank.JACK, D), _c(Rank.QUEEN, D),
            _c(Rank.KING, D), _c(Rank.ACE, D),
        ]
        ev = evaluate_hand(cards)
        assert ev.hand_type == HandType.ROYAL_FLUSH
        assert len(ev.scoring_cards) == 5

    def test_five_of_a_kind(self) -> None:
        cards = [
            _c(Rank.ACE, S), _c(Rank.ACE, H), _c(Rank.ACE, C),
            _c(Rank.ACE, D), _c(Rank.ACE, S),
        ]
        ev = evaluate_hand(cards)
        assert ev.hand_type == HandType.FIVE_OF_A_KIND
        assert len(ev.scoring_cards) == 5

    def test_flush_house(self) -> None:
        cards = [
            _c(Rank.KING, H), _c(Rank.KING, H), _c(Rank.KING, H),
            _c(Rank.FIVE, H), _c(Rank.FIVE, H),
        ]
        ev = evaluate_hand(cards)
        assert ev.hand_type == HandType.FLUSH_HOUSE
        assert len(ev.scoring_cards) == 5

    def test_flush_five(self) -> None:
        cards = [
            _c(Rank.SEVEN, C), _c(Rank.SEVEN, C), _c(Rank.SEVEN, C),
            _c(Rank.SEVEN, C), _c(Rank.SEVEN, C),
        ]
        ev = evaluate_hand(cards)
        assert ev.hand_type == HandType.FLUSH_FIVE
        assert len(ev.scoring_cards) == 5


# ===========================================================================
# Priority ordering
# ===========================================================================


class TestPriority:
    """Higher-ranked hands win over lower ones."""

    def test_full_house_over_three_of_a_kind(self) -> None:
        cards = [
            _c(Rank.KING, S), _c(Rank.KING, H), _c(Rank.KING, C),
            _c(Rank.TWO, D), _c(Rank.TWO, S),
        ]
        assert evaluate_hand(cards).hand_type == HandType.FULL_HOUSE

    def test_straight_flush_over_flush(self) -> None:
        cards = [
            _c(Rank.THREE, S), _c(Rank.FOUR, S), _c(Rank.FIVE, S),
            _c(Rank.SIX, S), _c(Rank.SEVEN, S),
        ]
        assert evaluate_hand(cards).hand_type == HandType.STRAIGHT_FLUSH

    def test_four_of_a_kind_over_flush(self) -> None:
        """4 of a kind (mixed suits) played with a 5th card of same suit doesn't make flush."""
        cards = [
            _c(Rank.ACE, S), _c(Rank.ACE, H), _c(Rank.ACE, C),
            _c(Rank.ACE, D), _c(Rank.TWO, S),
        ]
        assert evaluate_hand(cards).hand_type == HandType.FOUR_OF_A_KIND


# ===========================================================================
# Ace wrapping for straights
# ===========================================================================


class TestAceStraights:
    """Ace can be high or low, but not wrapping."""

    def test_ace_high_straight(self) -> None:
        cards = [
            _c(Rank.TEN, S), _c(Rank.JACK, H), _c(Rank.QUEEN, C),
            _c(Rank.KING, D), _c(Rank.ACE, S),
        ]
        ev = evaluate_hand(cards)
        assert ev.hand_type == HandType.STRAIGHT
        assert len(ev.scoring_cards) == 5

    def test_ace_low_straight(self) -> None:
        cards = [
            _c(Rank.ACE, S), _c(Rank.TWO, H), _c(Rank.THREE, C),
            _c(Rank.FOUR, D), _c(Rank.FIVE, S),
        ]
        ev = evaluate_hand(cards)
        assert ev.hand_type == HandType.STRAIGHT
        assert len(ev.scoring_cards) == 5

    def test_ace_wrap_not_straight(self) -> None:
        """Q-K-A-2-3 is NOT a straight."""
        cards = [
            _c(Rank.QUEEN, S), _c(Rank.KING, H), _c(Rank.ACE, C),
            _c(Rank.TWO, D), _c(Rank.THREE, S),
        ]
        ev = evaluate_hand(cards)
        assert ev.hand_type != HandType.STRAIGHT


# ===========================================================================
# Wild card handling
# ===========================================================================


class TestWildCards:
    """Wild enhancement counts as all suits for flush detection."""

    def test_wild_completes_flush(self) -> None:
        cards = [
            _c(Rank.TWO, S), _c(Rank.FOUR, S), _c(Rank.SIX, S),
            _c(Rank.EIGHT, S),
            _c(Rank.KING, H, enhancement=Enhancement.WILD),
        ]
        ev = evaluate_hand(cards)
        assert ev.hand_type == HandType.FLUSH
        assert len(ev.scoring_cards) == 5

    def test_wild_in_straight_flush(self) -> None:
        cards = [
            _c(Rank.FIVE, H), _c(Rank.SIX, H), _c(Rank.SEVEN, H),
            _c(Rank.EIGHT, H),
            _c(Rank.NINE, C, enhancement=Enhancement.WILD),
        ]
        ev = evaluate_hand(cards)
        assert ev.hand_type == HandType.STRAIGHT_FLUSH


# ===========================================================================
# Stone card handling
# ===========================================================================


class TestStoneCards:
    """Stone cards have no rank or suit — excluded from pattern detection."""

    def test_stone_excluded_from_pair(self) -> None:
        cards = [
            _c(Rank.ACE, S, enhancement=Enhancement.STONE),
            _c(Rank.ACE, H),
        ]
        ev = evaluate_hand(cards)
        assert ev.hand_type == HandType.HIGH_CARD

    def test_stone_excluded_from_flush(self) -> None:
        """4 Spades + 1 Stone ≠ 5-card flush (without Four Fingers)."""
        cards = [
            _c(Rank.TWO, S), _c(Rank.FOUR, S), _c(Rank.SIX, S),
            _c(Rank.EIGHT, S),
            _c(Rank.KING, S, enhancement=Enhancement.STONE),
        ]
        ev = evaluate_hand(cards)
        assert ev.hand_type != HandType.FLUSH

    def test_stone_is_non_scoring(self) -> None:
        cards = [
            _c(Rank.ACE, S),
            _c(Rank.TWO, H, enhancement=Enhancement.STONE),
        ]
        ev = evaluate_hand(cards)
        assert ev.hand_type == HandType.HIGH_CARD
        assert len(ev.scoring_cards) == 1
        assert len(ev.non_scoring_cards) == 1


# ===========================================================================
# Four Fingers modifier
# ===========================================================================


class TestFourFingers:
    """Flushes and straights need only 4 cards with Four Fingers."""

    def test_four_card_flush(self) -> None:
        cards = [
            _c(Rank.TWO, S), _c(Rank.FOUR, S), _c(Rank.SIX, S),
            _c(Rank.EIGHT, S), _c(Rank.KING, H),
        ]
        ev = evaluate_hand(cards, four_fingers=True)
        assert ev.hand_type == HandType.FLUSH
        assert len(ev.scoring_cards) == 4
        assert len(ev.non_scoring_cards) == 1

    def test_four_card_straight(self) -> None:
        cards = [
            _c(Rank.FIVE, S), _c(Rank.SIX, H), _c(Rank.SEVEN, C),
            _c(Rank.EIGHT, D),
        ]
        ev = evaluate_hand(cards, four_fingers=True)
        assert ev.hand_type == HandType.STRAIGHT
        assert len(ev.scoring_cards) == 4

    def test_four_card_straight_flush(self) -> None:
        cards = [
            _c(Rank.FIVE, H), _c(Rank.SIX, H), _c(Rank.SEVEN, H),
            _c(Rank.EIGHT, H),
        ]
        ev = evaluate_hand(cards, four_fingers=True)
        assert ev.hand_type == HandType.STRAIGHT_FLUSH


# ===========================================================================
# Shortcut modifier
# ===========================================================================


class TestShortcut:
    """Straights allow gaps of 1 rank with Shortcut."""

    def test_gap_of_one(self) -> None:
        cards = [
            _c(Rank.FIVE, S), _c(Rank.SIX, H), _c(Rank.EIGHT, C),
            _c(Rank.NINE, D), _c(Rank.TEN, S),
        ]
        ev = evaluate_hand(cards, shortcut=True)
        assert ev.hand_type == HandType.STRAIGHT

    def test_every_other_rank(self) -> None:
        """2-4-6-8-10 is a valid Shortcut straight."""
        cards = [
            _c(Rank.TWO, S), _c(Rank.FOUR, H), _c(Rank.SIX, C),
            _c(Rank.EIGHT, D), _c(Rank.TEN, S),
        ]
        ev = evaluate_hand(cards, shortcut=True)
        assert ev.hand_type == HandType.STRAIGHT


# ===========================================================================
# Smeared Joker modifier
# ===========================================================================


class TestSmearedJoker:
    """Hearts=Diamonds and Spades=Clubs for suit matching."""

    def test_smeared_red_flush(self) -> None:
        cards = [
            _c(Rank.TWO, H), _c(Rank.FOUR, D), _c(Rank.SIX, H),
            _c(Rank.EIGHT, D), _c(Rank.KING, H),
        ]
        ev = evaluate_hand(cards, smeared=True)
        assert ev.hand_type == HandType.FLUSH
        assert len(ev.scoring_cards) == 5

    def test_smeared_black_flush(self) -> None:
        cards = [
            _c(Rank.TWO, S), _c(Rank.FOUR, C), _c(Rank.SIX, S),
            _c(Rank.EIGHT, C), _c(Rank.KING, S),
        ]
        ev = evaluate_hand(cards, smeared=True)
        assert ev.hand_type == HandType.FLUSH

    def test_not_smeared_mixed_flush(self) -> None:
        """Without smeared, Hearts+Diamonds don't make a flush."""
        cards = [
            _c(Rank.TWO, H), _c(Rank.FOUR, D), _c(Rank.SIX, H),
            _c(Rank.EIGHT, D), _c(Rank.KING, H),
        ]
        ev = evaluate_hand(cards, smeared=False)
        assert ev.hand_type != HandType.FLUSH


# ===========================================================================
# Scoring vs non-scoring cards
# ===========================================================================


class TestScoringCards:
    """Verify correct scoring/non-scoring card classification."""

    def test_pair_non_scoring(self) -> None:
        cards = [
            _c(Rank.ACE, S), _c(Rank.ACE, H), _c(Rank.THREE, C),
        ]
        ev = evaluate_hand(cards)
        assert ev.hand_type == HandType.PAIR
        assert len(ev.scoring_cards) == 2
        assert len(ev.non_scoring_cards) == 1
        assert ev.non_scoring_cards[0].rank == Rank.THREE

    def test_four_of_a_kind_non_scoring_kicker(self) -> None:
        cards = [
            _c(Rank.QUEEN, S), _c(Rank.QUEEN, H), _c(Rank.QUEEN, C),
            _c(Rank.QUEEN, D), _c(Rank.TWO, S),
        ]
        ev = evaluate_hand(cards)
        scoring_ranks = {c.rank for c in ev.scoring_cards}
        assert scoring_ranks == {Rank.QUEEN}
        assert ev.non_scoring_cards[0].rank == Rank.TWO

    def test_scoring_cards_preserve_play_order(self) -> None:
        cards = [
            _c(Rank.THREE, S), _c(Rank.ACE, H), _c(Rank.ACE, C),
        ]
        ev = evaluate_hand(cards)
        assert ev.hand_type == HandType.PAIR
        assert ev.scoring_cards[0].suit == H
        assert ev.scoring_cards[1].suit == C

    def test_all_played_cards_preserved(self) -> None:
        cards = [_c(Rank.TWO, S), _c(Rank.KING, H)]
        ev = evaluate_hand(cards)
        assert ev.all_played_cards is not cards
        assert len(ev.all_played_cards) == 2
