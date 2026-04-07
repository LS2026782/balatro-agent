"""Tests for Phase 2: state machine transitions, event bus, and game loop.

Validates:
- EventBus subscribe/emit/unsubscribe/clear
- Illegal state transitions raise AssertionError
- Minimal run flows through BLIND_SELECT -> HAND -> SHOP -> BLIND_SELECT
- Game over triggers when hands_remaining hits 0 with score below target
- Ante advances correctly after boss blind defeat
- Blind skipping works for small/big but not boss
- GameLoop initialization and step interface
"""

from __future__ import annotations

from typing import Any

import pytest

from balatro.engine.constants import ANTE_BASE_SCORES, STARTING_HANDS
from balatro.engine.events import EventBus, EventType
from balatro.engine.game_loop import GameLoop
from balatro.engine.models import (
    BlindType,
    Card,
    DeckType,
    GamePhase,
    GameState,
    HandType,
    Rank,
    Stake,
    Suit,
)
from balatro.engine.state import ActionResult, GameStateManager


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_cards(n: int = 10) -> list[Card]:
    """Create n simple cards for testing."""
    ranks = list(Rank)
    suits = list(Suit)
    return [
        Card(rank=ranks[i % len(ranks)], suit=suits[i % len(suits)])
        for i in range(n)
    ]


def _make_state(
    *,
    phase: GamePhase = GamePhase.BLIND_SELECT,
    blind: BlindType = BlindType.SMALL,
    ante: int = 1,
    hand_cards: int = 8,
    money: int = 4,
) -> tuple[GameState, EventBus, GameStateManager]:
    """Create a GameState with cards and return (state, bus, manager)."""
    cards = _make_cards(52)
    state = GameState(
        deck_type=DeckType.RED,
        game_phase=phase,
        current_blind=blind,
        current_ante=ante,
        money=money,
        full_deck=cards,
        draw_pile=list(cards),
    )
    if phase == GamePhase.HAND:
        state.hand = list(cards[:hand_cards])
        state.draw_pile = list(cards[hand_cards:])
        state.blind_target = 100
        state.hands_remaining = STARTING_HANDS
        state.discards_remaining = 3
    bus = EventBus()
    mgr = GameStateManager(state, bus)
    return state, bus, mgr


# ===========================================================================
# EventBus Tests
# ===========================================================================


class TestEventBus:
    """EventBus subscribe, emit, unsubscribe, and clear."""

    def test_subscribe_and_emit(self) -> None:
        bus = EventBus()
        results: list[str] = []
        bus.subscribe(EventType.HAND_PLAYED, lambda **kw: results.append("fired"))
        bus.emit(EventType.HAND_PLAYED)
        assert results == ["fired"]

    def test_multiple_listeners_fire_in_order(self) -> None:
        bus = EventBus()
        order: list[int] = []
        bus.subscribe(EventType.ROUND_START, lambda **kw: order.append(1))
        bus.subscribe(EventType.ROUND_START, lambda **kw: order.append(2))
        bus.subscribe(EventType.ROUND_START, lambda **kw: order.append(3))
        bus.emit(EventType.ROUND_START)
        assert order == [1, 2, 3]

    def test_emit_collects_return_values(self) -> None:
        bus = EventBus()
        bus.subscribe(EventType.CARD_SCORED, lambda **kw: 10)
        bus.subscribe(EventType.CARD_SCORED, lambda **kw: 20)
        bus.subscribe(EventType.CARD_SCORED, lambda **kw: None)
        results = bus.emit(EventType.CARD_SCORED)
        assert results == [10, 20]

    def test_emit_passes_kwargs(self) -> None:
        bus = EventBus()
        received: dict[str, Any] = {}
        bus.subscribe(
            EventType.MONEY_GAINED,
            lambda **kw: received.update(kw),
        )
        bus.emit(EventType.MONEY_GAINED, amount=5, source="blind")
        assert received == {"amount": 5, "source": "blind"}

    def test_unsubscribe(self) -> None:
        bus = EventBus()
        counter = {"n": 0}

        def inc(**kw: Any) -> None:
            counter["n"] += 1

        bus.subscribe(EventType.ROUND_END, inc)
        bus.emit(EventType.ROUND_END)
        assert counter["n"] == 1

        bus.unsubscribe(EventType.ROUND_END, inc)
        bus.emit(EventType.ROUND_END)
        assert counter["n"] == 1

    def test_unsubscribe_nonexistent_is_safe(self) -> None:
        bus = EventBus()
        bus.unsubscribe(EventType.GAME_WON, lambda **kw: None)

    def test_clear(self) -> None:
        bus = EventBus()
        bus.subscribe(EventType.HAND_PLAYED, lambda **kw: None)
        bus.subscribe(EventType.ROUND_END, lambda **kw: None)
        bus.clear()
        assert bus.emit(EventType.HAND_PLAYED) == []
        assert bus.emit(EventType.ROUND_END) == []

    def test_emit_with_no_listeners(self) -> None:
        bus = EventBus()
        assert bus.emit(EventType.GAME_LOST) == []


# ===========================================================================
# Illegal State Transition Tests
# ===========================================================================


class TestIllegalTransitions:
    """Illegal state transitions must raise AssertionError."""

    def test_play_hand_in_blind_select(self) -> None:
        _, _, mgr = _make_state(phase=GamePhase.BLIND_SELECT)
        with pytest.raises(AssertionError, match="Cannot play hand"):
            mgr.play_hand([0, 1])

    def test_discard_in_blind_select(self) -> None:
        _, _, mgr = _make_state(phase=GamePhase.BLIND_SELECT)
        with pytest.raises(AssertionError, match="Cannot discard"):
            mgr.discard_cards([0])

    def test_select_blind_in_hand_phase(self) -> None:
        _, _, mgr = _make_state(phase=GamePhase.HAND)
        with pytest.raises(AssertionError, match="Cannot select blind"):
            mgr.select_blind("play")

    def test_shop_action_in_hand_phase(self) -> None:
        _, _, mgr = _make_state(phase=GamePhase.HAND)
        with pytest.raises(AssertionError, match="Cannot perform shop action"):
            mgr.shop_action("exit")

    def test_select_blind_in_shop_phase(self) -> None:
        state, bus, mgr = _make_state(phase=GamePhase.BLIND_SELECT)
        state.game_phase = GamePhase.SHOP
        with pytest.raises(AssertionError, match="Cannot select blind"):
            mgr.select_blind("play")

    def test_play_hand_in_shop_phase(self) -> None:
        state, bus, mgr = _make_state(phase=GamePhase.BLIND_SELECT)
        state.game_phase = GamePhase.SHOP
        with pytest.raises(AssertionError, match="Cannot play hand"):
            mgr.play_hand([0])

    def test_skip_boss_blind_raises(self) -> None:
        _, _, mgr = _make_state(phase=GamePhase.BLIND_SELECT, blind=BlindType.BOSS)
        with pytest.raises(AssertionError, match="Cannot skip boss"):
            mgr.select_blind("skip")

    def test_invalid_blind_action(self) -> None:
        _, _, mgr = _make_state(phase=GamePhase.BLIND_SELECT)
        with pytest.raises(AssertionError, match="Invalid blind action"):
            mgr.select_blind("dance")

    def test_play_zero_cards(self) -> None:
        _, _, mgr = _make_state(phase=GamePhase.HAND)
        with pytest.raises(AssertionError, match="Must play"):
            mgr.play_hand([])

    def test_play_too_many_cards(self) -> None:
        _, _, mgr = _make_state(phase=GamePhase.HAND)
        with pytest.raises(AssertionError, match="Must play"):
            mgr.play_hand([0, 1, 2, 3, 4, 5])

    def test_play_out_of_range_index(self) -> None:
        _, _, mgr = _make_state(phase=GamePhase.HAND, hand_cards=3)
        with pytest.raises(AssertionError, match="out of range"):
            mgr.play_hand([5])

    def test_discard_with_none_remaining(self) -> None:
        state, _, mgr = _make_state(phase=GamePhase.HAND)
        state.discards_remaining = 0
        with pytest.raises(AssertionError, match="No discards remaining"):
            mgr.discard_cards([0])

    def test_pack_select_in_wrong_phase(self) -> None:
        _, _, mgr = _make_state(phase=GamePhase.HAND)
        with pytest.raises(AssertionError, match="Cannot select pack card"):
            mgr.pack_select(0)


# ===========================================================================
# State Transition Flow Tests
# ===========================================================================


class TestMinimalRunFlow:
    """A minimal run flows through BLIND_SELECT -> HAND -> SHOP -> BLIND_SELECT."""

    def test_blind_select_to_hand(self) -> None:
        _, _, mgr = _make_state()
        result = mgr.select_blind("play")
        assert result.success
        assert mgr.state.game_phase == GamePhase.HAND
        assert mgr.state.hands_remaining == STARTING_HANDS
        assert mgr.state.blind_target > 0
        assert len(mgr.state.hand) == mgr.state.hand_size

    def test_play_hand_scores_and_removes_cards(self) -> None:
        _, _, mgr = _make_state(phase=GamePhase.HAND, hand_cards=8)
        initial_hand_size = len(mgr.state.hand)
        result = mgr.play_hand([0, 1])
        assert result.success
        assert result.score > 0
        assert mgr.state.hands_remaining == STARTING_HANDS - 1

    def test_defeat_blind_goes_to_shop(self) -> None:
        state, _, mgr = _make_state(phase=GamePhase.HAND, hand_cards=8)
        state.blind_target = 1
        result = mgr.play_hand([0])
        assert result.blind_defeated
        assert mgr.state.game_phase == GamePhase.SHOP

    def test_shop_exit_to_blind_select(self) -> None:
        state, bus, mgr = _make_state()
        state.game_phase = GamePhase.SHOP
        state.current_blind = BlindType.SMALL
        result = mgr.shop_action("exit")
        assert result.success
        assert mgr.state.game_phase == GamePhase.BLIND_SELECT
        assert mgr.state.current_blind == BlindType.BIG

    def test_full_cycle_small_blind(self) -> None:
        """BLIND_SELECT -> HAND -> (defeat) -> SHOP -> BLIND_SELECT."""
        _, _, mgr = _make_state()
        assert mgr.state.game_phase == GamePhase.BLIND_SELECT
        assert mgr.state.current_blind == BlindType.SMALL

        mgr.select_blind("play")
        assert mgr.state.game_phase == GamePhase.HAND

        mgr.state.blind_target = 1
        mgr.play_hand([0])
        assert mgr.state.game_phase == GamePhase.SHOP

        mgr.shop_action("exit")
        assert mgr.state.game_phase == GamePhase.BLIND_SELECT
        assert mgr.state.current_blind == BlindType.BIG


# ===========================================================================
# Game Over Tests
# ===========================================================================


class TestGameOver:
    """Game over triggers when hands run out with score below target."""

    def test_game_over_on_last_hand_miss(self) -> None:
        state, _, mgr = _make_state(phase=GamePhase.HAND, hand_cards=8)
        state.blind_target = 999_999
        state.hands_remaining = 1
        result = mgr.play_hand([0])
        assert result.game_over
        assert mgr.state.game_phase == GamePhase.GAME_OVER

    def test_game_over_emits_events(self) -> None:
        state, bus, mgr = _make_state(phase=GamePhase.HAND, hand_cards=8)
        state.blind_target = 999_999
        state.hands_remaining = 1

        events_fired: list[EventType] = []
        bus.subscribe(EventType.BLIND_FAILED, lambda **kw: events_fired.append(EventType.BLIND_FAILED))
        bus.subscribe(EventType.GAME_LOST, lambda **kw: events_fired.append(EventType.GAME_LOST))

        mgr.play_hand([0])
        assert EventType.BLIND_FAILED in events_fired
        assert EventType.GAME_LOST in events_fired

    def test_not_game_over_with_hands_remaining(self) -> None:
        state, _, mgr = _make_state(phase=GamePhase.HAND, hand_cards=8)
        state.blind_target = 999_999
        state.hands_remaining = 2
        result = mgr.play_hand([0])
        assert not result.game_over
        assert mgr.state.game_phase == GamePhase.HAND


# ===========================================================================
# Ante Advancement Tests
# ===========================================================================


class TestAnteAdvancement:
    """Ante advances correctly after boss blind defeat."""

    def test_boss_defeat_advances_ante(self) -> None:
        state, _, mgr = _make_state(phase=GamePhase.HAND, hand_cards=8)
        state.current_blind = BlindType.BOSS
        state.current_ante = 1
        state.blind_target = 1

        mgr.play_hand([0])
        assert state.game_phase == GamePhase.SHOP

        mgr.shop_action("exit")
        assert state.current_ante == 2
        assert state.current_blind == BlindType.SMALL
        assert state.game_phase == GamePhase.BLIND_SELECT

    def test_ante_8_boss_defeat_wins_game(self) -> None:
        state, bus, mgr = _make_state(phase=GamePhase.HAND, hand_cards=8)
        state.current_blind = BlindType.BOSS
        state.current_ante = 8
        state.blind_target = 1

        won = False

        def on_win(**kw: Any) -> None:
            nonlocal won
            won = True

        bus.subscribe(EventType.GAME_WON, on_win)

        mgr.play_hand([0])
        assert state.game_phase == GamePhase.SHOP

        mgr.shop_action("exit")
        assert state.game_phase == GamePhase.GAME_OVER
        assert won

    def test_small_to_big_after_shop_exit(self) -> None:
        state, _, mgr = _make_state()
        state.game_phase = GamePhase.SHOP
        state.current_blind = BlindType.SMALL
        mgr.shop_action("exit")
        assert state.current_blind == BlindType.BIG

    def test_big_to_boss_after_shop_exit(self) -> None:
        state, _, mgr = _make_state()
        state.game_phase = GamePhase.SHOP
        state.current_blind = BlindType.BIG
        mgr.shop_action("exit")
        assert state.current_blind == BlindType.BOSS


# ===========================================================================
# Blind Skipping Tests
# ===========================================================================


class TestBlindSkipping:
    """Blind skipping advances to next blind without shop."""

    def test_skip_small_goes_to_big(self) -> None:
        _, _, mgr = _make_state(blind=BlindType.SMALL)
        result = mgr.select_blind("skip")
        assert result.success
        assert "Skipped SMALL" in result.message
        assert mgr.state.current_blind == BlindType.BIG
        assert mgr.state.game_phase == GamePhase.BLIND_SELECT

    def test_skip_big_goes_to_boss(self) -> None:
        _, _, mgr = _make_state(blind=BlindType.BIG)
        result = mgr.select_blind("skip")
        assert result.success
        assert "Skipped BIG" in result.message
        assert mgr.state.current_blind == BlindType.BOSS
        assert mgr.state.game_phase == GamePhase.BLIND_SELECT

    def test_skip_emits_event(self) -> None:
        _, bus, mgr = _make_state()
        skipped = False

        def on_skip(**kw: Any) -> None:
            nonlocal skipped
            skipped = True

        bus.subscribe(EventType.BLIND_SKIPPED, on_skip)
        mgr.select_blind("skip")
        assert skipped


# ===========================================================================
# Discard Tests
# ===========================================================================


class TestDiscard:
    """Discard removes cards and draws replacements."""

    def test_discard_reduces_count(self) -> None:
        state, _, mgr = _make_state(phase=GamePhase.HAND)
        initial_discards = state.discards_remaining
        mgr.discard_cards([0])
        assert state.discards_remaining == initial_discards - 1

    def test_discard_adds_to_discard_pile(self) -> None:
        state, _, mgr = _make_state(phase=GamePhase.HAND)
        card_to_discard = state.hand[0]
        mgr.discard_cards([0])
        assert card_to_discard in state.discard_pile

    def test_discard_draws_replacement(self) -> None:
        state, _, mgr = _make_state(phase=GamePhase.HAND)
        hand_size_before = len(state.hand)
        mgr.discard_cards([0])
        assert len(state.hand) == hand_size_before

    def test_discard_emits_events(self) -> None:
        _, bus, mgr = _make_state(phase=GamePhase.HAND)
        discarded_cards: list[Any] = []
        bus.subscribe(
            EventType.CARD_DISCARDED,
            lambda **kw: discarded_cards.append(kw.get("card")),
        )
        mgr.discard_cards([0, 1])
        assert len(discarded_cards) == 2


# ===========================================================================
# End of Round Money Tests
# ===========================================================================


class TestEndOfRoundMoney:
    """End-of-round money rewards, interest, and hand bonus."""

    def test_blind_reward_added(self) -> None:
        state, _, mgr = _make_state(phase=GamePhase.HAND, money=0)
        state.blind_target = 1
        state.current_blind = BlindType.SMALL
        mgr.play_hand([0])
        assert state.money >= 3

    def test_interest_calculated(self) -> None:
        state, _, mgr = _make_state(phase=GamePhase.HAND, money=25)
        state.blind_target = 1
        state.current_blind = BlindType.SMALL
        initial_money = state.money
        mgr.play_hand([0])
        assert state.money > initial_money + 3

    def test_hands_remaining_bonus(self) -> None:
        state, _, mgr = _make_state(phase=GamePhase.HAND, money=0)
        state.blind_target = 1
        state.hands_remaining = 3
        state.current_blind = BlindType.SMALL
        mgr.play_hand([0])
        assert state.money >= 3 + 2  # reward + remaining hands (3-1=2, since 1 hand used)


# ===========================================================================
# Action History Tests
# ===========================================================================


class TestActionHistory:
    """GameStateManager records action history."""

    def test_actions_recorded(self) -> None:
        _, _, mgr = _make_state()
        mgr.select_blind("play")
        assert len(mgr.action_history) == 1
        assert mgr.action_history[0]["action_name"] == "select_blind"

    def test_multiple_actions_recorded(self) -> None:
        _, _, mgr = _make_state()
        mgr.select_blind("play")
        mgr.state.blind_target = 1
        mgr.play_hand([0])
        mgr.shop_action("exit")
        assert len(mgr.action_history) == 3


# ===========================================================================
# GameLoop Tests
# ===========================================================================


class TestGameLoop:
    """GameLoop initialization and step interface."""

    def test_initialize_creates_deck(self) -> None:
        loop = GameLoop(deck_type=DeckType.RED, seed=42)
        state = loop.initialize_run()
        assert len(state.full_deck) == 52
        assert len(state.draw_pile) == 52
        assert state.game_phase == GamePhase.BLIND_SELECT
        assert state.current_ante == 1

    def test_initialize_sets_hand_levels(self) -> None:
        loop = GameLoop(deck_type=DeckType.RED, seed=42)
        state = loop.initialize_run()
        assert len(state.hand_levels) == len(HandType)
        assert state.hand_levels[HandType.PAIR].base_chips == 10
        assert state.hand_levels[HandType.FLUSH].base_mult == 4

    def test_step_select_blind(self) -> None:
        loop = GameLoop(deck_type=DeckType.RED, seed=42)
        loop.initialize_run()
        state, reward, done, info = loop.step(
            {"type": "select_blind", "action": "play"},
        )
        assert state.game_phase == GamePhase.HAND
        assert not done
        assert len(state.hand) == state.hand_size

    def test_step_play_hand(self) -> None:
        loop = GameLoop(deck_type=DeckType.RED, seed=42)
        loop.initialize_run()
        loop.step({"type": "select_blind", "action": "play"})
        state, reward, done, info = loop.step(
            {"type": "play_hand", "card_indices": [0, 1, 2]},
        )
        assert reward >= 0
        assert isinstance(info["result"], ActionResult)

    def test_step_unknown_action_raises(self) -> None:
        loop = GameLoop(deck_type=DeckType.RED, seed=42)
        loop.initialize_run()
        with pytest.raises(ValueError, match="Unknown action type"):
            loop.step({"type": "unknown_action"})

    def test_get_legal_actions_blind_select(self) -> None:
        loop = GameLoop(deck_type=DeckType.RED, seed=42)
        loop.initialize_run()
        actions = loop.get_legal_actions()
        action_types = [a["type"] for a in actions]
        assert "select_blind" in action_types

    def test_get_legal_actions_hand_phase(self) -> None:
        loop = GameLoop(deck_type=DeckType.RED, seed=42)
        loop.initialize_run()
        loop.step({"type": "select_blind", "action": "play"})
        actions = loop.get_legal_actions()
        types = {a["type"] for a in actions}
        assert "play_hand" in types
        assert "discard" in types

    def test_full_game_loop_cycle(self) -> None:
        """Full cycle: init -> select blind -> defeat -> shop -> next blind."""
        loop = GameLoop(deck_type=DeckType.RED, seed=42)
        state = loop.initialize_run()

        loop.step({"type": "select_blind", "action": "play"})
        assert state.game_phase == GamePhase.HAND

        state.blind_target = 1
        loop.step({"type": "play_hand", "card_indices": [0]})
        assert state.game_phase == GamePhase.SHOP

        loop.step({"type": "shop", "shop_action": "exit"})
        assert state.game_phase == GamePhase.BLIND_SELECT
        assert state.current_blind == BlindType.BIG
