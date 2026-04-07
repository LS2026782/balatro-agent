"""Rule-based heuristic agent for generating training demonstrations.

Plays the strongest available poker hand on every HAND phase, always
plays blinds, always exits the shop, and skips packs.  Designed for
deterministic, competent card-play that the RL agent can imitate
during behavioral cloning (Phase 2B/2C).

The agent does **not** use any neural network — decisions are purely
rule-based analysis of the current ``GameState``.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from balatro.engine.models import Card, GamePhase, GameState, Rank
from balatro.env.action_space import (
    BLIND_SELECT_OFFSET,
    PACK_SELECT_OFFSET,
    PACK_SKIP_OFFSET,
    SHOP_EXIT_OFFSET,
    encode_action,
)

# Rank ordering for kicker comparison (higher = better).
_RANK_ORDER: dict[Rank, int] = {r: r.value for r in Rank}


# -----------------------------------------------------------------------
# Hand-finding helpers
# -----------------------------------------------------------------------


def _cards_by_rank(hand: list[Card]) -> dict[Rank, list[int]]:
    """Map each rank to the hand indices holding that rank."""
    groups: dict[Rank, list[int]] = {}
    for i, c in enumerate(hand):
        groups.setdefault(c.rank, []).append(i)
    return groups


def _cards_by_suit(hand: list[Card]) -> dict[int, list[int]]:
    """Map each suit value to the hand indices holding that suit."""
    groups: dict[int, list[int]] = {}
    for i, c in enumerate(hand):
        groups.setdefault(c.suit.value, []).append(i)
    return groups


def _best_kickers(
    hand: list[Card],
    exclude: set[int],
    n: int,
) -> list[int]:
    """Return indices of the ``n`` highest-ranked cards not in *exclude*."""
    candidates = [
        (i, _RANK_ORDER[hand[i].rank])
        for i in range(len(hand))
        if i not in exclude
    ]
    candidates.sort(key=lambda x: x[1], reverse=True)
    return [i for i, _ in candidates[:n]]


def _find_flush(hand: list[Card]) -> list[int] | None:
    """Return 5 card indices forming a flush, or ``None``."""
    by_suit = _cards_by_suit(hand)
    for _suit, indices in by_suit.items():
        if len(indices) >= 5:
            ranked = sorted(
                indices,
                key=lambda i: _RANK_ORDER[hand[i].rank],
                reverse=True,
            )
            return ranked[:5]
    return None


def _find_straight(hand: list[Card]) -> list[int] | None:
    """Return 5 card indices forming a straight, or ``None``.

    Handles ace-high (10-J-Q-K-A) and ace-low (A-2-3-4-5).
    """
    rank_to_indices: dict[int, list[int]] = {}
    for i, c in enumerate(hand):
        rank_to_indices.setdefault(c.rank.value, []).append(i)

    unique_ranks = sorted(rank_to_indices.keys(), reverse=True)

    for start_idx in range(len(unique_ranks)):
        start = unique_ranks[start_idx]
        run = [start]
        for j in range(start_idx + 1, len(unique_ranks)):
            if unique_ranks[j] == run[-1] - 1:
                run.append(unique_ranks[j])
                if len(run) == 5:
                    break
            elif unique_ranks[j] < run[-1] - 1:
                break
        if len(run) == 5:
            return [rank_to_indices[r][0] for r in run]

    # Ace-low: A-2-3-4-5  (Ace=14, then 2,3,4,5)
    if 14 in rank_to_indices:
        low_run = [5, 4, 3, 2]
        if all(r in rank_to_indices for r in low_run):
            result = [rank_to_indices[14][0]]
            result.extend(rank_to_indices[r][0] for r in low_run)
            return result

    return None


def _find_full_house(
    hand: list[Card],
) -> list[int] | None:
    """Return 5 card indices forming a full house, or ``None``.

    Picks the highest three-of-a-kind, then the highest remaining pair.
    """
    by_rank = _cards_by_rank(hand)
    trips = [
        (r, idxs)
        for r, idxs in by_rank.items()
        if len(idxs) >= 3
    ]
    if not trips:
        return None
    trips.sort(key=lambda x: _RANK_ORDER[x[0]], reverse=True)

    for trip_rank, trip_idxs in trips:
        pairs = [
            (r, idxs)
            for r, idxs in by_rank.items()
            if r != trip_rank and len(idxs) >= 2
        ]
        if pairs:
            pairs.sort(key=lambda x: _RANK_ORDER[x[0]], reverse=True)
            return trip_idxs[:3] + pairs[0][1][:2]
    return None


def _find_four_of_a_kind(
    hand: list[Card],
) -> list[int] | None:
    """Return 5 indices: the quad + best kicker, or ``None``."""
    by_rank = _cards_by_rank(hand)
    quads = [
        (r, idxs) for r, idxs in by_rank.items() if len(idxs) >= 4
    ]
    if not quads:
        return None
    quads.sort(key=lambda x: _RANK_ORDER[x[0]], reverse=True)
    q_idxs = quads[0][1][:4]
    kickers = _best_kickers(hand, set(q_idxs), 1)
    return q_idxs + kickers


def _find_three_of_a_kind(
    hand: list[Card],
) -> list[int] | None:
    """Return 5 indices: the trips + 2 best kickers, or ``None``."""
    by_rank = _cards_by_rank(hand)
    trips = [
        (r, idxs) for r, idxs in by_rank.items() if len(idxs) >= 3
    ]
    if not trips:
        return None
    trips.sort(key=lambda x: _RANK_ORDER[x[0]], reverse=True)
    t_idxs = trips[0][1][:3]
    kickers = _best_kickers(hand, set(t_idxs), 2)
    return t_idxs + kickers


def _find_two_pair(
    hand: list[Card],
) -> list[int] | None:
    """Return 5 indices: two pairs + best kicker, or ``None``."""
    by_rank = _cards_by_rank(hand)
    pairs = [
        (r, idxs) for r, idxs in by_rank.items() if len(idxs) >= 2
    ]
    if len(pairs) < 2:
        return None
    pairs.sort(key=lambda x: _RANK_ORDER[x[0]], reverse=True)
    p1 = pairs[0][1][:2]
    p2 = pairs[1][1][:2]
    used = set(p1 + p2)
    kickers = _best_kickers(hand, used, 1)
    return p1 + p2 + kickers


def _find_pair(
    hand: list[Card],
) -> list[int] | None:
    """Return 5 indices: the pair + 3 best kickers, or ``None``."""
    by_rank = _cards_by_rank(hand)
    pairs = [
        (r, idxs) for r, idxs in by_rank.items() if len(idxs) >= 2
    ]
    if not pairs:
        return None
    pairs.sort(key=lambda x: _RANK_ORDER[x[0]], reverse=True)
    p_idxs = pairs[0][1][:2]
    kickers = _best_kickers(hand, set(p_idxs), 3)
    return p_idxs + kickers


def _high_cards(hand: list[Card], n: int = 5) -> list[int]:
    """Return indices of the ``n`` highest-ranked cards."""
    ranked = sorted(
        range(len(hand)),
        key=lambda i: _RANK_ORDER[hand[i].rank],
        reverse=True,
    )
    return ranked[:n]


def _best_hand_indices(hand: list[Card]) -> list[int]:
    """Evaluate the hand and return the best 5-card selection.

    Priority: Flush > Straight > Full House > Four of a Kind >
    Three of a Kind > Two Pair > Pair > High Card.
    """
    target = min(5, len(hand))
    if target <= 0:
        return []

    if target < 5:
        return list(range(target))

    finders: list[Any] = [
        _find_flush,
        _find_straight,
        _find_full_house,
        _find_four_of_a_kind,
        _find_three_of_a_kind,
        _find_two_pair,
        _find_pair,
    ]
    for finder in finders:
        result = finder(hand)
        if result is not None:
            return result

    return _high_cards(hand, 5)


# -----------------------------------------------------------------------
# HeuristicAgent
# -----------------------------------------------------------------------


class HeuristicAgent:
    """Deterministic rule-based agent for generating demonstrations.

    Plays the strongest available poker hand in every HAND phase,
    always plays blinds, always exits the shop, and skips packs.
    """

    def select_action(
        self,
        state: GameState,
        action_mask: np.ndarray,
    ) -> int:
        """Return a flat action index for the given game state."""
        if state.game_phase == GamePhase.HAND:
            return self._hand_action(state, action_mask)
        if state.game_phase == GamePhase.BLIND_SELECT:
            return self._blind_select_action(action_mask)
        if state.game_phase == GamePhase.SHOP:
            return self._shop_action(action_mask)
        if state.game_phase == GamePhase.PACK_OPEN:
            return self._pack_action(action_mask)
        return self._fallback(action_mask)

    # -------------------------------------------------------------------
    # Phase handlers
    # -------------------------------------------------------------------

    def _hand_action(
        self,
        state: GameState,
        action_mask: np.ndarray,
    ) -> int:
        """Play the strongest available poker hand."""
        indices = _best_hand_indices(state.hand)
        if not indices:
            return self._fallback(action_mask)

        action = encode_action({
            "type": "play_hand",
            "card_indices": sorted(indices),
        })

        if action_mask[action]:
            return action

        return self._fallback(action_mask)

    def _blind_select_action(self, action_mask: np.ndarray) -> int:
        """Always play the blind."""
        action = BLIND_SELECT_OFFSET
        if action_mask[action]:
            return action
        return self._fallback(action_mask)

    def _shop_action(self, action_mask: np.ndarray) -> int:
        """Always exit the shop immediately."""
        action = SHOP_EXIT_OFFSET
        if action_mask[action]:
            return action
        return self._fallback(action_mask)

    def _pack_action(self, action_mask: np.ndarray) -> int:
        """Skip the pack, or select card 0 if skip is unavailable."""
        if action_mask[PACK_SKIP_OFFSET]:
            return PACK_SKIP_OFFSET
        if action_mask[PACK_SELECT_OFFSET]:
            return PACK_SELECT_OFFSET
        return self._fallback(action_mask)

    @staticmethod
    def _fallback(action_mask: np.ndarray) -> int:
        """Return the first legal action as a last resort."""
        legal = np.nonzero(action_mask)[0]
        if len(legal) == 0:
            return 0
        return int(legal[0])
