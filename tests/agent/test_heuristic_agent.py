"""Tests for the rule-based heuristic agent (Phase 2A).

Covers all game phases and the poker-hand evaluation priority chain:
Flush > Straight > Full House > Four of a Kind > Three of a Kind >
Two Pair > Pair > High Card.
"""

from __future__ import annotations

import numpy as np
import pytest

from balatro.agent.heuristic_agent import (
    HeuristicAgent,
    _best_hand_indices,
    _find_flush,
    _find_four_of_a_kind,
    _find_full_house,
    _find_pair,
    _find_straight,
    _find_three_of_a_kind,
    _find_two_pair,
    _high_cards,
)
from balatro.engine.models import Card, DeckType, GamePhase, GameState, Rank, Suit
from balatro.env.action_space import (
    BLIND_SELECT_OFFSET,
    PACK_SKIP_OFFSET,
    SHOP_EXIT_OFFSET,
    TOTAL_ACTIONS,
    compute_action_mask,
    decode_action,
)


# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------

def _c(rank: Rank, suit: Suit = Suit.SPADES) -> Card:
    """Shorthand card constructor."""
    return Card(rank=rank, suit=suit)


def _hand(*specs: tuple[Rank, Suit]) -> list[Card]:
    return [Card(rank=r, suit=s) for r, s in specs]


def _state_with_hand(
    cards: list[Card],
    phase: GamePhase = GamePhase.HAND,
    **kw: object,
) -> GameState:
    """Build a minimal GameState with the given hand."""
    return GameState(
        deck_type=DeckType.RED,
        game_phase=phase,
        hand=cards,
        hands_remaining=4,
        discards_remaining=3,
        hand_size=8,
        **kw,  # type: ignore[arg-type]
    )


def _mask_for(state: GameState) -> np.ndarray:
    return compute_action_mask(state).astype(np.float32)


def _selected_indices(action_idx: int) -> list[int]:
    """Decode a flat action index and return the selected card indices."""
    decoded = decode_action(action_idx)
    return sorted(decoded.get("card_indices", []))


# -----------------------------------------------------------------------
# Flush detection
# -----------------------------------------------------------------------


class TestFlush:
    def test_finds_flush(self) -> None:
        """5 hearts should be detected as a flush."""
        cards = _hand(
            (Rank.TWO, Suit.HEARTS), (Rank.FIVE, Suit.HEARTS),
            (Rank.SEVEN, Suit.HEARTS), (Rank.JACK, Suit.HEARTS),
            (Rank.ACE, Suit.HEARTS), (Rank.THREE, Suit.SPADES),
            (Rank.KING, Suit.CLUBS),
        )
        result = _find_flush(cards)
        assert result is not None
        suits = {cards[i].suit for i in result}
        assert len(suits) == 1
        assert Suit.HEARTS in suits
        assert len(result) == 5

    def test_flush_over_straight(self) -> None:
        """Flush should be chosen over a straight when both exist."""
        cards = _hand(
            (Rank.TWO, Suit.HEARTS), (Rank.THREE, Suit.HEARTS),
            (Rank.FOUR, Suit.HEARTS), (Rank.FIVE, Suit.HEARTS),
            (Rank.SEVEN, Suit.HEARTS), (Rank.SIX, Suit.SPADES),
        )
        best = _best_hand_indices(cards)
        suits = {cards[i].suit for i in best}
        assert suits == {Suit.HEARTS}

    def test_no_flush(self) -> None:
        cards = _hand(
            (Rank.TWO, Suit.HEARTS), (Rank.THREE, Suit.HEARTS),
            (Rank.FOUR, Suit.HEARTS), (Rank.FIVE, Suit.HEARTS),
            (Rank.SIX, Suit.SPADES),
        )
        assert _find_flush(cards) is None


# -----------------------------------------------------------------------
# Straight detection
# -----------------------------------------------------------------------


class TestStraight:
    def test_basic_straight(self) -> None:
        cards = _hand(
            (Rank.THREE, Suit.HEARTS), (Rank.FOUR, Suit.SPADES),
            (Rank.FIVE, Suit.CLUBS), (Rank.SIX, Suit.DIAMONDS),
            (Rank.SEVEN, Suit.HEARTS), (Rank.KING, Suit.SPADES),
        )
        result = _find_straight(cards)
        assert result is not None
        ranks = sorted(cards[i].rank.value for i in result)
        assert ranks == [3, 4, 5, 6, 7]

    def test_ace_high_straight(self) -> None:
        cards = _hand(
            (Rank.TEN, Suit.HEARTS), (Rank.JACK, Suit.SPADES),
            (Rank.QUEEN, Suit.CLUBS), (Rank.KING, Suit.DIAMONDS),
            (Rank.ACE, Suit.HEARTS), (Rank.TWO, Suit.SPADES),
        )
        result = _find_straight(cards)
        assert result is not None
        ranks = sorted(cards[i].rank.value for i in result)
        assert ranks == [10, 11, 12, 13, 14]

    def test_ace_low_straight(self) -> None:
        cards = _hand(
            (Rank.ACE, Suit.HEARTS), (Rank.TWO, Suit.SPADES),
            (Rank.THREE, Suit.CLUBS), (Rank.FOUR, Suit.DIAMONDS),
            (Rank.FIVE, Suit.HEARTS), (Rank.KING, Suit.SPADES),
        )
        result = _find_straight(cards)
        assert result is not None
        ranks = sorted(cards[i].rank.value for i in result)
        assert ranks == [2, 3, 4, 5, 14]

    def test_no_straight(self) -> None:
        cards = _hand(
            (Rank.TWO, Suit.HEARTS), (Rank.FOUR, Suit.SPADES),
            (Rank.SIX, Suit.CLUBS), (Rank.EIGHT, Suit.DIAMONDS),
            (Rank.TEN, Suit.HEARTS),
        )
        assert _find_straight(cards) is None


# -----------------------------------------------------------------------
# Full House
# -----------------------------------------------------------------------


class TestFullHouse:
    def test_finds_full_house(self) -> None:
        cards = _hand(
            (Rank.KING, Suit.HEARTS), (Rank.KING, Suit.SPADES),
            (Rank.KING, Suit.CLUBS), (Rank.FIVE, Suit.DIAMONDS),
            (Rank.FIVE, Suit.HEARTS), (Rank.TWO, Suit.SPADES),
        )
        result = _find_full_house(cards)
        assert result is not None
        ranks = [cards[i].rank for i in result]
        assert ranks.count(Rank.KING) == 3
        assert ranks.count(Rank.FIVE) == 2

    def test_full_house_over_two_pair(self) -> None:
        """Full house should be chosen over two pair."""
        cards = _hand(
            (Rank.KING, Suit.HEARTS), (Rank.KING, Suit.SPADES),
            (Rank.KING, Suit.CLUBS), (Rank.FIVE, Suit.DIAMONDS),
            (Rank.FIVE, Suit.HEARTS), (Rank.ACE, Suit.SPADES),
            (Rank.ACE, Suit.CLUBS),
        )
        best = _best_hand_indices(cards)
        ranks = [cards[i].rank for i in best]
        assert ranks.count(Rank.KING) == 3
        assert ranks.count(Rank.FIVE) + ranks.count(Rank.ACE) == 2


# -----------------------------------------------------------------------
# Four of a Kind
# -----------------------------------------------------------------------


class TestFourOfAKind:
    def test_finds_quads(self) -> None:
        cards = _hand(
            (Rank.NINE, Suit.HEARTS), (Rank.NINE, Suit.SPADES),
            (Rank.NINE, Suit.CLUBS), (Rank.NINE, Suit.DIAMONDS),
            (Rank.ACE, Suit.HEARTS), (Rank.TWO, Suit.SPADES),
        )
        result = _find_four_of_a_kind(cards)
        assert result is not None
        assert len(result) == 5
        ranks = [cards[i].rank for i in result]
        assert ranks.count(Rank.NINE) == 4
        assert Rank.ACE in ranks

    def test_quads_best_kicker(self) -> None:
        """The kicker should be the highest non-quad card."""
        cards = _hand(
            (Rank.THREE, Suit.HEARTS), (Rank.THREE, Suit.SPADES),
            (Rank.THREE, Suit.CLUBS), (Rank.THREE, Suit.DIAMONDS),
            (Rank.TWO, Suit.HEARTS), (Rank.KING, Suit.SPADES),
        )
        result = _find_four_of_a_kind(cards)
        assert result is not None
        kicker_idx = [i for i in result if cards[i].rank != Rank.THREE]
        assert len(kicker_idx) == 1
        assert cards[kicker_idx[0]].rank == Rank.KING


# -----------------------------------------------------------------------
# Three of a Kind
# -----------------------------------------------------------------------


class TestThreeOfAKind:
    def test_finds_trips(self) -> None:
        cards = _hand(
            (Rank.JACK, Suit.HEARTS), (Rank.JACK, Suit.SPADES),
            (Rank.JACK, Suit.CLUBS), (Rank.TWO, Suit.DIAMONDS),
            (Rank.FIVE, Suit.HEARTS), (Rank.KING, Suit.SPADES),
        )
        result = _find_three_of_a_kind(cards)
        assert result is not None
        assert len(result) == 5
        ranks = [cards[i].rank for i in result]
        assert ranks.count(Rank.JACK) == 3
        kicker_ranks = sorted(
            [cards[i].rank.value for i in result if cards[i].rank != Rank.JACK],
            reverse=True,
        )
        assert kicker_ranks == [13, 5]


# -----------------------------------------------------------------------
# Two Pair
# -----------------------------------------------------------------------


class TestTwoPair:
    def test_finds_two_pair(self) -> None:
        cards = _hand(
            (Rank.ACE, Suit.HEARTS), (Rank.ACE, Suit.SPADES),
            (Rank.FIVE, Suit.CLUBS), (Rank.FIVE, Suit.DIAMONDS),
            (Rank.KING, Suit.HEARTS), (Rank.TWO, Suit.SPADES),
        )
        result = _find_two_pair(cards)
        assert result is not None
        assert len(result) == 5
        ranks = [cards[i].rank for i in result]
        assert ranks.count(Rank.ACE) == 2
        assert ranks.count(Rank.FIVE) == 2
        kicker_ranks = [r for r in ranks if r not in (Rank.ACE, Rank.FIVE)]
        assert kicker_ranks == [Rank.KING]


# -----------------------------------------------------------------------
# Pair
# -----------------------------------------------------------------------


class TestPair:
    def test_finds_pair(self) -> None:
        cards = _hand(
            (Rank.QUEEN, Suit.HEARTS), (Rank.QUEEN, Suit.SPADES),
            (Rank.TWO, Suit.CLUBS), (Rank.FIVE, Suit.DIAMONDS),
            (Rank.KING, Suit.HEARTS), (Rank.SEVEN, Suit.SPADES),
        )
        result = _find_pair(cards)
        assert result is not None
        assert len(result) == 5
        ranks = [cards[i].rank for i in result]
        assert ranks.count(Rank.QUEEN) == 2
        kicker_ranks = sorted(
            [cards[i].rank.value for i in result if cards[i].rank != Rank.QUEEN],
            reverse=True,
        )
        assert kicker_ranks == [13, 7, 5]


# -----------------------------------------------------------------------
# High Card
# -----------------------------------------------------------------------


class TestHighCard:
    def test_picks_five_highest(self) -> None:
        cards = _hand(
            (Rank.TWO, Suit.HEARTS), (Rank.THREE, Suit.SPADES),
            (Rank.FIVE, Suit.CLUBS), (Rank.SEVEN, Suit.DIAMONDS),
            (Rank.NINE, Suit.HEARTS), (Rank.JACK, Suit.SPADES),
            (Rank.ACE, Suit.CLUBS),
        )
        result = _high_cards(cards, 5)
        rank_vals = sorted(
            [cards[i].rank.value for i in result], reverse=True,
        )
        assert rank_vals == [14, 11, 9, 7, 5]


# -----------------------------------------------------------------------
# Priority chain integration
# -----------------------------------------------------------------------


class TestHandPriority:
    def test_flush_beats_straight(self) -> None:
        """When both flush and straight are possible, flush wins."""
        cards = _hand(
            (Rank.TWO, Suit.HEARTS), (Rank.THREE, Suit.HEARTS),
            (Rank.FOUR, Suit.HEARTS), (Rank.FIVE, Suit.HEARTS),
            (Rank.SEVEN, Suit.HEARTS),
            (Rank.SIX, Suit.SPADES),
        )
        best = _best_hand_indices(cards)
        suits = {cards[i].suit for i in best}
        assert suits == {Suit.HEARTS}

    def test_straight_beats_full_house(self) -> None:
        """Straight should be preferred over full house."""
        cards = _hand(
            (Rank.FIVE, Suit.HEARTS), (Rank.FIVE, Suit.SPADES),
            (Rank.FIVE, Suit.CLUBS),
            (Rank.SIX, Suit.DIAMONDS), (Rank.SIX, Suit.HEARTS),
            (Rank.SEVEN, Suit.SPADES), (Rank.EIGHT, Suit.CLUBS),
            (Rank.NINE, Suit.DIAMONDS),
        )
        best = _best_hand_indices(cards)
        ranks = sorted(cards[i].rank.value for i in best)
        assert ranks == [5, 6, 7, 8, 9]


# -----------------------------------------------------------------------
# BLIND_SELECT phase
# -----------------------------------------------------------------------


class TestBlindSelect:
    def test_always_plays_blind(self) -> None:
        state = GameState(
            deck_type=DeckType.RED,
            game_phase=GamePhase.BLIND_SELECT,
        )
        mask = _mask_for(state)
        agent = HeuristicAgent()
        action = agent.select_action(state, mask)
        assert action == BLIND_SELECT_OFFSET


# -----------------------------------------------------------------------
# SHOP phase
# -----------------------------------------------------------------------


class TestShop:
    def test_always_exits_shop(self) -> None:
        state = GameState(
            deck_type=DeckType.RED,
            game_phase=GamePhase.SHOP,
        )
        mask = _mask_for(state)
        agent = HeuristicAgent()
        action = agent.select_action(state, mask)
        assert action == SHOP_EXIT_OFFSET


# -----------------------------------------------------------------------
# PACK_OPEN phase
# -----------------------------------------------------------------------


class TestPackOpen:
    def test_skips_pack(self) -> None:
        state = GameState(
            deck_type=DeckType.RED,
            game_phase=GamePhase.PACK_OPEN,
        )
        mask = np.zeros(TOTAL_ACTIONS, dtype=np.float32)
        mask[PACK_SKIP_OFFSET] = 1.0
        agent = HeuristicAgent()
        action = agent.select_action(state, mask)
        assert action == PACK_SKIP_OFFSET


# -----------------------------------------------------------------------
# Action mask compliance
# -----------------------------------------------------------------------


class TestActionMaskCompliance:
    def test_never_returns_masked_action(self) -> None:
        """The returned action must always be legal per the mask."""
        agent = HeuristicAgent()
        cards = _hand(
            (Rank.ACE, Suit.HEARTS), (Rank.KING, Suit.SPADES),
            (Rank.QUEEN, Suit.CLUBS), (Rank.JACK, Suit.DIAMONDS),
            (Rank.TEN, Suit.HEARTS), (Rank.NINE, Suit.SPADES),
            (Rank.EIGHT, Suit.CLUBS), (Rank.SEVEN, Suit.DIAMONDS),
        )
        state = _state_with_hand(cards)
        mask = _mask_for(state)
        action = agent.select_action(state, mask)
        assert mask[action] == 1.0

    def test_fallback_when_ideal_masked(self) -> None:
        """If the ideal action is masked, the agent picks the first legal."""
        state = GameState(
            deck_type=DeckType.RED,
            game_phase=GamePhase.BLIND_SELECT,
        )
        mask = np.zeros(TOTAL_ACTIONS, dtype=np.float32)
        mask[BLIND_SELECT_OFFSET + 1] = 1.0
        agent = HeuristicAgent()
        action = agent.select_action(state, mask)
        assert mask[action] == 1.0


# -----------------------------------------------------------------------
# Small hand (fewer than 5 cards)
# -----------------------------------------------------------------------


class TestSmallHand:
    def test_fewer_than_five_cards(self) -> None:
        """With fewer than 5 cards, all available cards should be played."""
        cards = _hand(
            (Rank.ACE, Suit.HEARTS), (Rank.KING, Suit.SPADES),
            (Rank.QUEEN, Suit.CLUBS),
        )
        state = _state_with_hand(cards)
        mask = _mask_for(state)
        agent = HeuristicAgent()
        action = agent.select_action(state, mask)
        decoded = decode_action(action)
        assert decoded["type"] == "play_hand"
        assert sorted(decoded["card_indices"]) == [0, 1, 2]

    def test_single_card_hand(self) -> None:
        cards = [_c(Rank.FIVE)]
        state = _state_with_hand(cards)
        mask = _mask_for(state)
        agent = HeuristicAgent()
        action = agent.select_action(state, mask)
        decoded = decode_action(action)
        assert decoded["type"] == "play_hand"
        assert decoded["card_indices"] == [0]

    def test_empty_hand_fallback(self) -> None:
        """Empty hand should not crash — falls back to first legal."""
        state = _state_with_hand([])
        mask = np.zeros(TOTAL_ACTIONS, dtype=np.float32)
        mask[SHOP_EXIT_OFFSET] = 1.0
        agent = HeuristicAgent()
        action = agent.select_action(state, mask)
        assert mask[action] == 1.0


# -----------------------------------------------------------------------
# Full integration: HeuristicAgent plays through the env
# -----------------------------------------------------------------------


class TestIntegration:
    def test_plays_full_game(self) -> None:
        """The heuristic agent completes a full game without error."""
        from balatro.env.balatro_env import BalatroEnv
        from balatro.env.action_space import compute_action_mask

        env = BalatroEnv(deck_type=DeckType.RED, seed=42)
        obs, info = env.reset()
        mask = info["action_mask"].astype(np.float32)
        agent = HeuristicAgent()

        assert env.game is not None
        for _ in range(2000):
            state = env.game.state_manager.state
            action = agent.select_action(state, mask)
            assert mask[action], f"Illegal action {action}"
            obs, reward, terminated, truncated, info = env.step(action)
            mask = info["action_mask"].astype(np.float32)
            if terminated or truncated:
                break

        assert state.game_phase == GamePhase.GAME_OVER or terminated
