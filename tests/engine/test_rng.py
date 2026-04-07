"""Tests for Phase 8: SeededRNG, fork isolation, and full engine reproducibility."""

from __future__ import annotations

import pytest

from balatro.engine.game_loop import GameLoop
from balatro.engine.models import DeckType, GamePhase, Stake
from balatro.engine.rng import SeededRNG


# ===========================================================================
# SeededRNG basic operations
# ===========================================================================


class TestSeededRNGBasics:
    """Core RNG functionality."""

    def test_deterministic_random(self) -> None:
        r1 = SeededRNG(42)
        r2 = SeededRNG(42)
        assert [r1.random() for _ in range(10)] == [r2.random() for _ in range(10)]

    def test_deterministic_randint(self) -> None:
        r1 = SeededRNG(7)
        r2 = SeededRNG(7)
        assert [r1.randint(1, 100) for _ in range(10)] == [r2.randint(1, 100) for _ in range(10)]

    def test_deterministic_choice(self) -> None:
        items = ["a", "b", "c", "d", "e"]
        r1 = SeededRNG(99)
        r2 = SeededRNG(99)
        assert [r1.choice(items) for _ in range(10)] == [r2.choice(items) for _ in range(10)]

    def test_deterministic_shuffle(self) -> None:
        lst1 = list(range(20))
        lst2 = list(range(20))
        SeededRNG(55).shuffle(lst1)
        SeededRNG(55).shuffle(lst2)
        assert lst1 == lst2

    def test_deterministic_sample(self) -> None:
        pop = list(range(50))
        s1 = SeededRNG(33).sample(pop, 10)
        s2 = SeededRNG(33).sample(pop, 10)
        assert s1 == s2

    def test_deterministic_weighted_choice(self) -> None:
        weights = {"A": 0.5, "B": 0.3, "C": 0.2}
        r1 = SeededRNG(11)
        r2 = SeededRNG(11)
        assert [r1.weighted_choice(weights) for _ in range(20)] == [
            r2.weighted_choice(weights) for _ in range(20)
        ]

    def test_different_seeds_differ(self) -> None:
        r1 = SeededRNG(100)
        r2 = SeededRNG(200)
        assert [r1.random() for _ in range(5)] != [r2.random() for _ in range(5)]

    def test_call_count(self) -> None:
        rng = SeededRNG(1)
        assert rng.call_count == 0
        rng.random()
        assert rng.call_count == 1
        rng.randint(1, 10)
        assert rng.call_count == 2
        rng.choice([1, 2, 3])
        assert rng.call_count == 3
        rng.shuffle([1, 2, 3])
        assert rng.call_count == 4
        rng.sample([1, 2, 3, 4, 5], 2)
        assert rng.call_count == 5

    def test_seed_stored(self) -> None:
        rng = SeededRNG(12345)
        assert rng.seed == 12345


# ===========================================================================
# fork() tests
# ===========================================================================


class TestFork:
    """Verify forked RNG behavior."""

    def test_same_label_same_seed_identical(self) -> None:
        parent1 = SeededRNG(42)
        parent2 = SeededRNG(42)
        child1 = parent1.fork("shop_generation")
        child2 = parent2.fork("shop_generation")
        assert [child1.random() for _ in range(20)] == [child2.random() for _ in range(20)]

    def test_different_labels_differ(self) -> None:
        parent = SeededRNG(42)
        shop = parent.fork("shop_generation")
        deck = parent.fork("deck_shuffle")
        assert [shop.random() for _ in range(10)] != [deck.random() for _ in range(10)]

    def test_different_parent_seeds_differ(self) -> None:
        child1 = SeededRNG(100).fork("shop_generation")
        child2 = SeededRNG(200).fork("shop_generation")
        assert [child1.random() for _ in range(10)] != [child2.random() for _ in range(10)]

    def test_fork_does_not_advance_parent(self) -> None:
        parent = SeededRNG(42)
        v_before = parent.random()
        parent2 = SeededRNG(42)
        _ = parent2.fork("anything")
        v_after = parent2.random()
        assert v_before == v_after

    def test_child_independent_of_parent_calls(self) -> None:
        """Calls on the child do not change the parent sequence."""
        parent = SeededRNG(42)
        child = parent.fork("label")
        parent_before = parent.random()

        parent2 = SeededRNG(42)
        child2 = parent2.fork("label")
        for _ in range(100):
            child2.random()
        parent_after = parent2.random()

        assert parent_before == parent_after

    def test_fork_child_has_seed(self) -> None:
        parent = SeededRNG(42)
        child = parent.fork("test")
        expected_seed = hash((42, "test")) & 0xFFFFFFFF
        assert child.seed == expected_seed

    def test_all_subsystem_labels(self) -> None:
        """All six subsystem forks produce distinct sequences."""
        labels = [
            "deck_shuffle", "shop_generation", "pack_contents",
            "boss_blind_selection", "lucky_card", "glass_card",
        ]
        parent = SeededRNG(42)
        children = [parent.fork(label) for label in labels]
        sequences = [tuple(c.random() for _ in range(5)) for c in children]
        assert len(set(sequences)) == len(labels)


# ===========================================================================
# GameLoop forked RNG subsystems
# ===========================================================================


class TestGameLoopRNG:
    """Verify GameLoop exposes forked RNGs."""

    def test_gameloop_has_all_rng_forks(self) -> None:
        gl = GameLoop(DeckType.RED, seed=42)
        assert isinstance(gl.rng_deck_shuffle, SeededRNG)
        assert isinstance(gl.rng_shop, SeededRNG)
        assert isinstance(gl.rng_pack, SeededRNG)
        assert isinstance(gl.rng_boss, SeededRNG)
        assert isinstance(gl.rng_lucky, SeededRNG)
        assert isinstance(gl.rng_glass, SeededRNG)

    def test_same_seed_same_forks(self) -> None:
        gl1 = GameLoop(DeckType.RED, seed=42)
        gl2 = GameLoop(DeckType.RED, seed=42)
        assert gl1.rng_deck_shuffle.seed == gl2.rng_deck_shuffle.seed
        assert gl1.rng_shop.seed == gl2.rng_shop.seed
        assert gl1.rng_pack.seed == gl2.rng_pack.seed
        assert gl1.rng_boss.seed == gl2.rng_boss.seed
        assert gl1.rng_lucky.seed == gl2.rng_lucky.seed
        assert gl1.rng_glass.seed == gl2.rng_glass.seed

    def test_different_seeds_different_forks(self) -> None:
        gl1 = GameLoop(DeckType.RED, seed=42)
        gl2 = GameLoop(DeckType.RED, seed=99)
        assert gl1.rng_deck_shuffle.seed != gl2.rng_deck_shuffle.seed


# ===========================================================================
# Full engine reproducibility
# ===========================================================================


def _run_game_actions(gl: GameLoop) -> None:
    """Run an identical action sequence on a GameLoop.

    Performs 10+ deterministic actions: initialize, play through small
    blind, enter shop, exit shop, play through big blind, etc.
    """
    gl.initialize_run()
    state = gl.state_manager.state

    # 1. Select small blind → play
    gl.step({"type": "select_blind", "action": "play"})

    # 2-5. Play four hands of the first available cards (indices 0..4)
    for _ in range(4):
        if state.game_phase != GamePhase.HAND:
            break
        n = min(5, len(state.hand))
        gl.step({"type": "play_hand", "card_indices": list(range(n))})

    # 6. If still in hand phase, discard once
    if state.game_phase == GamePhase.HAND and state.discards_remaining > 0:
        n = min(3, len(state.hand))
        gl.step({"type": "discard", "card_indices": list(range(n))})

    # 7. Keep playing until we pass the blind or run out of hands
    for _ in range(10):
        if state.game_phase != GamePhase.HAND:
            break
        n = min(5, len(state.hand))
        if n == 0:
            break
        gl.step({"type": "play_hand", "card_indices": list(range(n))})

    # 8. If in shop, exit
    if state.game_phase == GamePhase.SHOP:
        gl.step({"type": "shop", "shop_action": "exit"})

    # 9. If blind select, skip or play
    if state.game_phase == GamePhase.BLIND_SELECT:
        gl.step({"type": "select_blind", "action": "play"})

    # 10-13. Play more hands
    for _ in range(4):
        if state.game_phase != GamePhase.HAND:
            break
        n = min(5, len(state.hand))
        if n == 0:
            break
        gl.step({"type": "play_hand", "card_indices": list(range(n))})


class TestReproducibility:
    """Two identical-seed game loops produce byte-identical states."""

    def test_identical_seeds_identical_states(self) -> None:
        gl1 = GameLoop(DeckType.RED, seed=12345)
        gl2 = GameLoop(DeckType.RED, seed=12345)

        _run_game_actions(gl1)
        _run_game_actions(gl2)

        s1 = gl1.state_manager.state
        s2 = gl2.state_manager.state

        assert s1.money == s2.money
        assert s1.current_ante == s2.current_ante
        assert s1.current_blind == s2.current_blind
        assert s1.game_phase == s2.game_phase
        assert s1.hands_remaining == s2.hands_remaining
        assert s1.discards_remaining == s2.discards_remaining
        assert s1.current_score == s2.current_score
        assert s1.hand_size == s2.hand_size

        assert len(s1.hand) == len(s2.hand)
        for c1, c2 in zip(s1.hand, s2.hand):
            assert c1.rank == c2.rank
            assert c1.suit == c2.suit

        assert len(s1.draw_pile) == len(s2.draw_pile)
        for c1, c2 in zip(s1.draw_pile, s2.draw_pile):
            assert c1.rank == c2.rank
            assert c1.suit == c2.suit

        assert len(s1.discard_pile) == len(s2.discard_pile)
        for c1, c2 in zip(s1.discard_pile, s2.discard_pile):
            assert c1.rank == c2.rank
            assert c1.suit == c2.suit

        assert len(s1.full_deck) == len(s2.full_deck)
        assert len(s1.action_history) == len(s2.action_history)

    def test_different_seeds_different_states(self) -> None:
        gl1 = GameLoop(DeckType.RED, seed=11111)
        gl2 = GameLoop(DeckType.RED, seed=22222)

        _run_game_actions(gl1)
        _run_game_actions(gl2)

        s1 = gl1.state_manager.state
        s2 = gl2.state_manager.state

        draw1 = [(c.rank, c.suit) for c in s1.draw_pile]
        draw2 = [(c.rank, c.suit) for c in s2.draw_pile]
        hand1 = [(c.rank, c.suit) for c in s1.hand]
        hand2 = [(c.rank, c.suit) for c in s2.hand]
        assert draw1 != draw2 or hand1 != hand2

    @pytest.mark.parametrize("deck_type", [DeckType.BLUE, DeckType.YELLOW, DeckType.BLACK])
    def test_reproducibility_across_decks(self, deck_type: DeckType) -> None:
        gl1 = GameLoop(deck_type, seed=99999)
        gl2 = GameLoop(deck_type, seed=99999)

        _run_game_actions(gl1)
        _run_game_actions(gl2)

        s1 = gl1.state_manager.state
        s2 = gl2.state_manager.state

        assert s1.money == s2.money
        assert s1.current_ante == s2.current_ante
        assert s1.game_phase == s2.game_phase
        assert s1.current_score == s2.current_score
        assert len(s1.hand) == len(s2.hand)
        assert len(s1.draw_pile) == len(s2.draw_pile)

    def test_erratic_deck_reproducibility(self) -> None:
        """Erratic deck (random card composition) also deterministic."""
        gl1 = GameLoop(DeckType.ERRATIC, seed=77777)
        gl2 = GameLoop(DeckType.ERRATIC, seed=77777)

        gl1.initialize_run()
        gl2.initialize_run()

        s1 = gl1.state_manager.state
        s2 = gl2.state_manager.state

        deck1 = [(c.rank, c.suit) for c in s1.full_deck]
        deck2 = [(c.rank, c.suit) for c in s2.full_deck]
        assert deck1 == deck2
