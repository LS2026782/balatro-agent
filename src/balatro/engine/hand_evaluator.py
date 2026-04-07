"""Hand evaluation module for identifying poker hand types from played cards.

Determines the best hand type from 1-5 played cards, identifies which cards
contribute to the hand (scoring cards), and accounts for Wild, Stone, and
Joker modifiers (Four Fingers, Shortcut, Smeared Joker).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from balatro.engine.models import (
    Card,
    Enhancement,
    HandType,
    Rank,
    RANK_ORDER,
    Suit,
)


# ---------------------------------------------------------------------------
# Hand containment table — which hand types "contain" which sub-hands
# ---------------------------------------------------------------------------

_CONTAINS: dict[HandType, frozenset[HandType]] = {
    HandType.HIGH_CARD: frozenset(),
    HandType.PAIR: frozenset({HandType.PAIR}),
    HandType.TWO_PAIR: frozenset({HandType.TWO_PAIR, HandType.PAIR}),
    HandType.THREE_OF_A_KIND: frozenset({HandType.THREE_OF_A_KIND, HandType.PAIR}),
    HandType.STRAIGHT: frozenset({HandType.STRAIGHT}),
    HandType.FLUSH: frozenset({HandType.FLUSH}),
    HandType.FULL_HOUSE: frozenset({
        HandType.FULL_HOUSE, HandType.THREE_OF_A_KIND,
        HandType.TWO_PAIR, HandType.PAIR,
    }),
    HandType.FOUR_OF_A_KIND: frozenset({
        HandType.FOUR_OF_A_KIND, HandType.THREE_OF_A_KIND, HandType.PAIR,
    }),
    HandType.STRAIGHT_FLUSH: frozenset({
        HandType.STRAIGHT_FLUSH, HandType.STRAIGHT, HandType.FLUSH,
    }),
    HandType.ROYAL_FLUSH: frozenset({
        HandType.ROYAL_FLUSH, HandType.STRAIGHT_FLUSH,
        HandType.STRAIGHT, HandType.FLUSH,
    }),
    HandType.FIVE_OF_A_KIND: frozenset({
        HandType.FIVE_OF_A_KIND, HandType.FOUR_OF_A_KIND,
        HandType.THREE_OF_A_KIND, HandType.PAIR,
    }),
    HandType.FLUSH_HOUSE: frozenset({
        HandType.FLUSH_HOUSE, HandType.FULL_HOUSE, HandType.FLUSH,
        HandType.THREE_OF_A_KIND, HandType.TWO_PAIR, HandType.PAIR,
    }),
    HandType.FLUSH_FIVE: frozenset({
        HandType.FLUSH_FIVE, HandType.FIVE_OF_A_KIND, HandType.FLUSH,
        HandType.FOUR_OF_A_KIND, HandType.THREE_OF_A_KIND, HandType.PAIR,
    }),
}


def hand_contains(actual: HandType, check: HandType) -> bool:
    """Return True if *actual* hand type 'contains' the *check* sub-hand.

    In Balatro, higher hands contain their component sub-hands.  For example,
    a Three of a Kind 'contains' a Pair.  Notably, Four of a Kind does NOT
    contain Two Pair.
    """
    return check in _CONTAINS.get(actual, frozenset())


@dataclass
class HandEvaluation:
    """Result of evaluating a played hand."""

    hand_type: HandType
    scoring_cards: list[Card]
    non_scoring_cards: list[Card]
    all_played_cards: list[Card]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def evaluate_hand(
    played_cards: list[Card],
    *,
    four_fingers: bool = False,
    shortcut: bool = False,
    smeared: bool = False,
) -> HandEvaluation:
    """Evaluate played cards and return the best hand type with scoring cards.

    Args:
        played_cards: The 1-5 cards played, in left-to-right order.
        four_fingers: If True, flushes and straights need only 4 cards.
        shortcut: If True, straights allow gaps of 1 rank.
        smeared: If True, Hearts=Diamonds and Spades=Clubs for suit matching.
    """
    all_cards = list(played_cards)
    rankable = [c for c in all_cards if c.enhancement != Enhancement.STONE]
    n = len(rankable)

    if n == 0:
        return _build(HandType.HIGH_CARD, [], all_cards)

    rank_counts = Counter(c.rank for c in rankable)
    counts_desc = sorted(rank_counts.values(), reverse=True)
    max_count = counts_desc[0]

    flush_min = 4 if four_fingers else 5
    straight_min = 4 if four_fingers else 5
    max_gap = 2 if shortcut else 1

    flush_suit = _find_flush_suit(rankable, flush_min, smeared)
    has_flush = flush_suit is not None

    # --- 1. FLUSH_FIVE: 5 same rank + all same suit ---
    if n >= 5 and max_count >= 5:
        scoring = _select_n_of_rank(all_cards, _best_rank(rank_counts, 5), 5)
        if _all_share_suit(scoring, smeared):
            return _build(HandType.FLUSH_FIVE, scoring, all_cards)

    # --- 2. FLUSH_HOUSE: full house + all same suit ---
    if n >= 5 and has_flush:
        fh = _full_house_ranks(rank_counts)
        if fh is not None:
            scoring = _select_full_house(all_cards, fh)
            if _all_share_suit(scoring, smeared):
                return _build(HandType.FLUSH_HOUSE, scoring, all_cards)

    # --- 3. FIVE_OF_A_KIND ---
    if max_count >= 5:
        scoring = _select_n_of_rank(all_cards, _best_rank(rank_counts, 5), 5)
        return _build(HandType.FIVE_OF_A_KIND, scoring, all_cards)

    # --- 4-5. ROYAL_FLUSH / STRAIGHT_FLUSH ---
    if has_flush:
        flush_cards = _get_suit_cards(rankable, flush_suit, smeared)
        sr = _find_straight_ranks(flush_cards, straight_min, max_gap)
        if sr is not None:
            scoring = _select_straight_flush(all_cards, sr, flush_suit, smeared)
            if _is_royal(sr):
                return _build(HandType.ROYAL_FLUSH, scoring, all_cards)
            return _build(HandType.STRAIGHT_FLUSH, scoring, all_cards)

    # --- 6. FOUR_OF_A_KIND ---
    if max_count >= 4:
        scoring = _select_n_of_rank(all_cards, _best_rank(rank_counts, 4), 4)
        return _build(HandType.FOUR_OF_A_KIND, scoring, all_cards)

    # --- 7. FULL_HOUSE ---
    if n >= 5:
        fh = _full_house_ranks(rank_counts)
        if fh is not None:
            return _build(HandType.FULL_HOUSE, _select_full_house(all_cards, fh), all_cards)

    # --- 8. FLUSH ---
    if has_flush:
        scoring = _select_flush(all_cards, flush_suit, smeared)
        return _build(HandType.FLUSH, scoring, all_cards)

    # --- 9. STRAIGHT ---
    sr = _find_straight_ranks(rankable, straight_min, max_gap)
    if sr is not None:
        scoring = _select_one_per_rank(all_cards, sr)
        return _build(HandType.STRAIGHT, scoring, all_cards)

    # --- 10. THREE_OF_A_KIND ---
    if max_count >= 3:
        scoring = _select_n_of_rank(all_cards, _best_rank(rank_counts, 3), 3)
        return _build(HandType.THREE_OF_A_KIND, scoring, all_cards)

    # --- 11. TWO_PAIR ---
    pair_ranks = sorted(
        [r for r, c in rank_counts.items() if c >= 2],
        key=lambda r: RANK_ORDER[r],
        reverse=True,
    )
    if len(pair_ranks) >= 2:
        scoring = _select_two_pair(all_cards, pair_ranks[0], pair_ranks[1])
        return _build(HandType.TWO_PAIR, scoring, all_cards)

    # --- 12. PAIR ---
    if max_count >= 2:
        scoring = _select_n_of_rank(all_cards, _best_rank(rank_counts, 2), 2)
        return _build(HandType.PAIR, scoring, all_cards)

    # --- 13. HIGH_CARD ---
    highest = max(rankable, key=lambda c: RANK_ORDER[c.rank])
    return _build(HandType.HIGH_CARD, [highest], all_cards)


# ---------------------------------------------------------------------------
# Suit helpers
# ---------------------------------------------------------------------------


def _effective_suits(card: Card, smeared: bool) -> frozenset[Suit]:
    """Return all suits a card counts as."""
    if card.enhancement == Enhancement.STONE:
        return frozenset()
    if card.enhancement == Enhancement.WILD:
        return frozenset(Suit)
    if smeared:
        if card.suit in (Suit.HEARTS, Suit.DIAMONDS):
            return frozenset({Suit.HEARTS, Suit.DIAMONDS})
        return frozenset({Suit.SPADES, Suit.CLUBS})
    return frozenset({card.suit})


def _find_flush_suit(
    cards: list[Card], min_count: int, smeared: bool,
) -> Suit | None:
    """Find a suit that at least min_count cards share, or None."""
    best_suit: Suit | None = None
    best_count = 0
    for suit in Suit:
        count = sum(1 for c in cards if suit in _effective_suits(c, smeared))
        if count >= min_count and count > best_count:
            best_suit = suit
            best_count = count
    return best_suit


def _get_suit_cards(
    cards: list[Card], suit: Suit, smeared: bool,
) -> list[Card]:
    """Return cards that count as the given suit."""
    return [c for c in cards if suit in _effective_suits(c, smeared)]


def _all_share_suit(cards: list[Card], smeared: bool) -> bool:
    """Check if all cards share at least one common suit."""
    if not cards:
        return True
    common = _effective_suits(cards[0], smeared)
    for c in cards[1:]:
        common = common & _effective_suits(c, smeared)
    return bool(common)


# ---------------------------------------------------------------------------
# Straight helpers
# ---------------------------------------------------------------------------


def _find_straight_ranks(
    cards: list[Card], min_count: int, max_gap: int,
) -> list[Rank] | None:
    """Find ranks forming the best straight, or None."""
    unique_ranks = sorted(
        set(c.rank for c in cards), key=lambda r: RANK_ORDER[r],
    )
    if len(unique_ranks) < min_count:
        return None

    ordinals = [RANK_ORDER[r] for r in unique_ranks]
    run = _find_best_run(ordinals, min_count, max_gap)
    if run is not None:
        target = set(run)
        return [r for r in unique_ranks if RANK_ORDER[r] in target]

    if Rank.ACE in unique_ranks:
        low_map = {r: (1 if r == Rank.ACE else RANK_ORDER[r]) for r in unique_ranks}
        reordered = sorted(unique_ranks, key=lambda r: low_map[r])
        ordinals_low = [low_map[r] for r in reordered]
        run = _find_best_run(ordinals_low, min_count, max_gap)
        if run is not None:
            target = set(run)
            return [r for r in reordered if low_map[r] in target]

    return None


def _find_best_run(
    ordinals: list[int], min_count: int, max_gap: int,
) -> list[int] | None:
    """Find the highest consecutive run of min_count values with max_gap."""
    unique = sorted(set(ordinals))
    if len(unique) < min_count:
        return None
    best: list[int] | None = None
    for end in range(min_count - 1, len(unique)):
        start = end - min_count + 1
        window = unique[start : end + 1]
        if all(window[i] - window[i - 1] <= max_gap for i in range(1, len(window))):
            best = list(window)
    return best


def _is_royal(straight_ranks: list[Rank]) -> bool:
    """Check if the straight ranks form 10-J-Q-K-A."""
    return set(straight_ranks) == {Rank.TEN, Rank.JACK, Rank.QUEEN, Rank.KING, Rank.ACE}


# ---------------------------------------------------------------------------
# Rank helpers
# ---------------------------------------------------------------------------


def _best_rank(rank_counts: Counter[Rank], min_count: int) -> Rank:
    """Return the highest rank with at least min_count occurrences."""
    return max(
        (r for r, c in rank_counts.items() if c >= min_count),
        key=lambda r: RANK_ORDER[r],
    )


def _full_house_ranks(rank_counts: Counter[Rank]) -> tuple[Rank, Rank] | None:
    """Return (three_rank, two_rank) for a full house, or None."""
    threes = [r for r, c in rank_counts.items() if c >= 3]
    if not threes:
        return None
    three_rank = max(threes, key=lambda r: RANK_ORDER[r])
    twos = [r for r, c in rank_counts.items() if c >= 2 and r != three_rank]
    if not twos:
        return None
    two_rank = max(twos, key=lambda r: RANK_ORDER[r])
    return three_rank, two_rank


# ---------------------------------------------------------------------------
# Card selection helpers (preserve play order)
# ---------------------------------------------------------------------------


def _select_n_of_rank(all_cards: list[Card], rank: Rank, n: int) -> list[Card]:
    """Pick up to n non-Stone cards of the given rank, in play order."""
    result: list[Card] = []
    for c in all_cards:
        if c.enhancement != Enhancement.STONE and c.rank == rank and len(result) < n:
            result.append(c)
    return result


def _select_one_per_rank(all_cards: list[Card], target_ranks: list[Rank]) -> list[Card]:
    """Pick one non-Stone card per target rank, in play order."""
    used: set[Rank] = set()
    target_set = set(target_ranks)
    result: list[Card] = []
    for c in all_cards:
        if c.enhancement == Enhancement.STONE:
            continue
        if c.rank in target_set and c.rank not in used:
            result.append(c)
            used.add(c.rank)
    return result


def _select_full_house(
    all_cards: list[Card], fh: tuple[Rank, Rank],
) -> list[Card]:
    """Select 3 + 2 cards for a full house, preserving play order."""
    three_rank, two_rank = fh
    remaining = {three_rank: 3, two_rank: 2}
    result: list[Card] = []
    for c in all_cards:
        if c.enhancement == Enhancement.STONE:
            continue
        need = remaining.get(c.rank, 0)
        if need > 0:
            result.append(c)
            remaining[c.rank] = need - 1
    return result


def _select_two_pair(
    all_cards: list[Card], rank1: Rank, rank2: Rank,
) -> list[Card]:
    """Select 2 + 2 cards for two pair, preserving play order."""
    remaining = {rank1: 2, rank2: 2}
    result: list[Card] = []
    for c in all_cards:
        if c.enhancement == Enhancement.STONE:
            continue
        need = remaining.get(c.rank, 0)
        if need > 0:
            result.append(c)
            remaining[c.rank] = need - 1
    return result


def _select_flush(
    all_cards: list[Card], suit: Suit, smeared: bool,
) -> list[Card]:
    """Select all non-Stone cards matching the flush suit, in play order."""
    return [
        c for c in all_cards
        if c.enhancement != Enhancement.STONE and suit in _effective_suits(c, smeared)
    ]


def _select_straight_flush(
    all_cards: list[Card],
    target_ranks: list[Rank],
    suit: Suit,
    smeared: bool,
) -> list[Card]:
    """Select one card per straight rank that also matches the flush suit."""
    used: set[Rank] = set()
    target_set = set(target_ranks)
    result: list[Card] = []
    for c in all_cards:
        if c.enhancement == Enhancement.STONE:
            continue
        if c.rank in target_set and c.rank not in used:
            if suit in _effective_suits(c, smeared):
                result.append(c)
                used.add(c.rank)
    return result


# ---------------------------------------------------------------------------
# Result builder
# ---------------------------------------------------------------------------


def _build(
    hand_type: HandType,
    scoring_cards: list[Card],
    all_cards: list[Card],
) -> HandEvaluation:
    """Build a HandEvaluation with correct scoring/non-scoring split."""
    scoring_ids = {id(c) for c in scoring_cards}
    non_scoring = [c for c in all_cards if id(c) not in scoring_ids]
    return HandEvaluation(
        hand_type=hand_type,
        scoring_cards=scoring_cards,
        non_scoring_cards=non_scoring,
        all_played_cards=all_cards,
    )
