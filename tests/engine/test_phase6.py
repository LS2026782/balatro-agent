"""Tests for Phase 6: Economy, Shop, and Boss Blinds."""

from __future__ import annotations

import pytest

from balatro.engine.constants import HAND_BASE_VALUES
from balatro.engine.economy import EconomyManager
from balatro.engine.events import EventBus
from balatro.engine.models import (
    BlindType,
    Card,
    DeckType,
    Edition,
    Enhancement,
    GameState,
    HandLevel,
    HandType,
    JokerCard,
    JokerRarity,
    Rank,
    Suit,
)
from balatro.engine.rng import SeededRNG
from balatro.engine.shop import ShopGenerator, ShopState
from balatro.engine.boss_blinds import (
    BOSS_BLIND_HANDLERS,
    BossBlindHandler,
    create_boss_handler,
    is_boss_suppressed,
)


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


def _card(rank: Rank = Rank.ACE, suit: Suit = Suit.SPADES, **kw: object) -> Card:
    return Card(rank=rank, suit=suit, **kw)  # type: ignore[arg-type]


def _joker(name: str, **kw: object) -> JokerCard:
    return JokerCard(
        joker_id=0, name=name, description="",
        rarity=JokerRarity.COMMON, cost=2, **kw,  # type: ignore[arg-type]
    )


# ===========================================================================
# Economy Tests
# ===========================================================================


class TestEconomyManager:
    """Verify payout calculations."""

    def test_base_blind_reward_small(self) -> None:
        em = EconomyManager()
        state = _state(money=0, hands_remaining=0)
        payout = em.calculate_end_of_round_payout(state, BlindType.SMALL)
        assert payout >= 3  # SMALL = $3

    def test_base_blind_reward_big(self) -> None:
        em = EconomyManager()
        state = _state(money=0, hands_remaining=0)
        payout = em.calculate_end_of_round_payout(state, BlindType.BIG)
        assert payout >= 4  # BIG = $4

    def test_interest_calculation(self) -> None:
        em = EconomyManager()
        state = _state(money=17, hands_remaining=0)
        payout = em.calculate_end_of_round_payout(state, BlindType.SMALL)
        # $3 base + $3 interest (17//5=3) + 0 hands = $6
        assert payout == 6

    def test_interest_capped(self) -> None:
        em = EconomyManager()
        state = _state(money=100, hands_remaining=0, interest_cap=5)
        payout = em.calculate_end_of_round_payout(state, BlindType.SMALL)
        # $3 base + $5 interest (cap) + 0 hands = $8
        assert payout == 8

    def test_remaining_hands_bonus(self) -> None:
        em = EconomyManager()
        state = _state(money=0, hands_remaining=3)
        payout = em.calculate_end_of_round_payout(state, BlindType.SMALL)
        # $3 base + $0 interest + $3 hands = $6
        assert payout == 6

    def test_gold_cards_in_hand(self) -> None:
        em = EconomyManager()
        gold1 = _card(enhancement=Enhancement.GOLD)
        gold2 = _card(Rank.KING, enhancement=Enhancement.GOLD)
        normal = _card(Rank.TWO)
        state = _state(money=0, hands_remaining=0, hand=[gold1, gold2, normal])
        payout = em.calculate_end_of_round_payout(state, BlindType.SMALL)
        # $3 base + $0 interest + $0 hands + $6 gold = $9
        assert payout == 9

    def test_golden_joker_money(self) -> None:
        em = EconomyManager()
        state = _state(
            money=0, hands_remaining=0,
            jokers=[_joker("Golden Joker")],
        )
        payout = em.calculate_end_of_round_payout(state, BlindType.SMALL)
        # $3 base + $4 golden joker = $7
        assert payout == 7

    def test_delayed_gratification(self) -> None:
        em = EconomyManager()
        state = _state(
            money=0, hands_remaining=0, discards_remaining=3,
            jokers=[_joker("Delayed Gratification")],
        )
        payout = em.calculate_end_of_round_payout(state, BlindType.SMALL)
        # $3 base + $6 (2*3 discards) = $9
        assert payout == 9

    def test_green_deck_no_interest(self) -> None:
        em = EconomyManager()
        state = GameState(
            deck_type=DeckType.GREEN,
            hand_levels={},
            money=100,
            hands_remaining=0,
        )
        payout = em.calculate_end_of_round_payout(state, BlindType.SMALL)
        # $3 base + $0 interest (Green Deck) + $0 hands = $3
        assert payout == 3

    def test_apply_payout_adds_to_money(self) -> None:
        em = EconomyManager()
        state = _state(money=10, hands_remaining=0)
        payout = em.apply_payout(state, BlindType.SMALL)
        assert state.money == 10 + payout

    def test_can_spend_normal(self) -> None:
        em = EconomyManager()
        state = _state(money=10)
        assert em.can_spend(state, 10)
        assert not em.can_spend(state, 11)

    def test_can_spend_credit_card(self) -> None:
        em = EconomyManager()
        state = _state(money=5, jokers=[_joker("Credit Card")])
        assert em.can_spend(state, 25)
        assert not em.can_spend(state, 26)

    def test_spend_deducts(self) -> None:
        em = EconomyManager()
        state = _state(money=10)
        assert em.spend(state, 7)
        assert state.money == 3

    def test_spend_rejects_if_cant_afford(self) -> None:
        em = EconomyManager()
        state = _state(money=5)
        assert not em.spend(state, 6)
        assert state.money == 5

    def test_combined_payout(self) -> None:
        em = EconomyManager()
        gold = _card(enhancement=Enhancement.GOLD)
        state = _state(
            money=25, hands_remaining=2,
            hand=[gold],
            jokers=[_joker("Golden Joker")],
            interest_cap=5,
        )
        payout = em.calculate_end_of_round_payout(state, BlindType.BIG)
        # $4 base + $5 interest (25//5=5, cap 5) + $2 hands + $4 golden + $3 gold = $18
        assert payout == 18


# ===========================================================================
# Shop Tests
# ===========================================================================


class TestSeededRNG:
    """Verify SeededRNG produces deterministic results."""

    def test_same_seed_same_sequence(self) -> None:
        r1 = SeededRNG(42)
        r2 = SeededRNG(42)
        for _ in range(20):
            assert r1.random() == r2.random()

    def test_different_seeds_different(self) -> None:
        r1 = SeededRNG(42)
        r2 = SeededRNG(99)
        results1 = [r1.random() for _ in range(10)]
        results2 = [r2.random() for _ in range(10)]
        assert results1 != results2

    def test_weighted_choice_deterministic(self) -> None:
        r1 = SeededRNG(42)
        r2 = SeededRNG(42)
        w = {"a": 0.5, "b": 0.3, "c": 0.2}
        for _ in range(10):
            assert r1.weighted_choice(w) == r2.weighted_choice(w)

    def test_call_count(self) -> None:
        rng = SeededRNG(42)
        assert rng.call_count == 0
        rng.random()
        rng.randint(1, 10)
        assert rng.call_count == 2


class TestShopGenerator:
    """Verify shop generation is deterministic and well-formed."""

    def test_same_seed_same_shop(self) -> None:
        gen = ShopGenerator()
        state = _state()
        shop1 = gen.generate_shop(state, SeededRNG(12345))
        shop2 = gen.generate_shop(state, SeededRNG(12345))
        assert len(shop1.card_slots) == len(shop2.card_slots)
        for s1, s2 in zip(shop1.card_slots, shop2.card_slots):
            assert s1.name == s2.name
            assert s1.item_type == s2.item_type
            assert s1.cost == s2.cost

    def test_different_seed_different_shop(self) -> None:
        gen = ShopGenerator()
        state = _state()
        shop1 = gen.generate_shop(state, SeededRNG(111))
        shop2 = gen.generate_shop(state, SeededRNG(222))
        names1 = [s.name for s in shop1.card_slots]
        names2 = [s.name for s in shop2.card_slots]
        assert names1 != names2

    def test_shop_has_correct_slot_counts(self) -> None:
        gen = ShopGenerator()
        state = _state()
        shop = gen.generate_shop(state, SeededRNG(42))
        assert len(shop.card_slots) == state.shop_card_slots
        assert len(shop.pack_slots) == 2
        assert shop.voucher_slot is not None

    def test_shop_item_types_valid(self) -> None:
        gen = ShopGenerator()
        state = _state()
        shop = gen.generate_shop(state, SeededRNG(42))
        for item in shop.card_slots:
            assert item.item_type in {"joker", "tarot", "planet"}
        for pack in shop.pack_slots:
            assert pack.item_type == "booster_pack"
        assert shop.voucher_slot.item_type == "voucher"

    def test_reroll_changes_card_slots_only(self) -> None:
        gen = ShopGenerator()
        state = _state()
        rng = SeededRNG(42)
        shop = gen.generate_shop(state, rng)
        orig_packs = [(p.name, p.cost) for p in shop.pack_slots]
        orig_voucher = shop.voucher_slot.name if shop.voucher_slot else ""
        gen.reroll_shop(state, rng, shop)
        new_packs = [(p.name, p.cost) for p in shop.pack_slots]
        assert new_packs == orig_packs
        assert shop.voucher_slot is not None
        assert shop.voucher_slot.name == orig_voucher

    def test_discount_applied(self) -> None:
        from balatro.engine.vouchers import apply_voucher
        from balatro.engine.models import Voucher
        state = _state()
        v = Voucher(voucher_id=0, name="Clearance Sale", description="")
        apply_voucher(v, state)
        gen = ShopGenerator()
        shop = gen.generate_shop(state, SeededRNG(42))
        for item in shop.card_slots:
            if item.item_type == "joker" and item.rarity == "common":
                assert item.cost == 3  # int(4 * 0.75) = 3


# ===========================================================================
# Boss Blind Tests
# ===========================================================================


class TestBossBlindHandlers:
    """Verify boss blind effects."""

    def test_the_hook_discards_2(self) -> None:
        boss = create_boss_handler("The Hook")
        cards = [_card(Rank(r)) for r in range(2, 7)]
        state = _state(hand=list(cards), discard_pile=[])
        boss.on_hand_played(state)
        assert len(state.hand) == 3
        assert len(state.discard_pile) == 2

    def test_the_flint_halves_base(self) -> None:
        boss = create_boss_handler("The Flint")
        state = _state()
        orig_chips = state.hand_levels[HandType.PAIR].base_chips
        orig_mult = state.hand_levels[HandType.PAIR].base_mult
        boss.activate(state, EventBus())
        assert state.hand_levels[HandType.PAIR].base_chips == orig_chips // 2
        assert state.hand_levels[HandType.PAIR].base_mult == max(1, orig_mult // 2)
        boss.deactivate(state, EventBus())
        assert state.hand_levels[HandType.PAIR].base_chips == orig_chips
        assert state.hand_levels[HandType.PAIR].base_mult == orig_mult

    def test_the_wall_doubles_target(self) -> None:
        boss = create_boss_handler("The Wall")
        state = _state(blind_target=300)
        boss.activate(state, EventBus())
        assert state.blind_target == 600

    def test_the_psychic_requires_5_cards(self) -> None:
        boss = create_boss_handler("The Psychic")
        cards_5 = [_card(Rank(r)) for r in range(2, 7)]
        cards_3 = [_card(Rank(r)) for r in range(2, 5)]
        state = _state()
        assert boss.is_hand_valid(state, cards_5)
        assert not boss.is_hand_valid(state, cards_3)

    def test_the_eye_no_repeat_types(self) -> None:
        boss = create_boss_handler("The Eye")
        state = _state()
        boss.activate(state, EventBus())
        assert boss.is_hand_type_allowed(HandType.PAIR)
        boss.record_hand_type(HandType.PAIR)
        assert not boss.is_hand_type_allowed(HandType.PAIR)
        assert boss.is_hand_type_allowed(HandType.FLUSH)
        boss.deactivate(state, EventBus())

    def test_the_mouth_locks_hand_type(self) -> None:
        boss = create_boss_handler("The Mouth")
        state = _state()
        boss.activate(state, EventBus())
        assert boss.is_hand_type_allowed(HandType.PAIR)
        boss.lock_hand_type(HandType.PAIR)
        assert boss.is_hand_type_allowed(HandType.PAIR)
        assert not boss.is_hand_type_allowed(HandType.FLUSH)
        boss.deactivate(state, EventBus())

    def test_the_needle_sets_1_hand(self) -> None:
        boss = create_boss_handler("The Needle")
        state = _state(hands_remaining=4)
        boss.activate(state, EventBus())
        assert state.hands_remaining == 1

    def test_the_manacle_reduces_hand_size(self) -> None:
        boss = create_boss_handler("The Manacle")
        state = _state(hand_size=8)
        boss.activate(state, EventBus())
        assert state.hand_size == 7
        boss.deactivate(state, EventBus())
        assert state.hand_size == 8

    def test_the_club_debuffs_clubs(self) -> None:
        boss = create_boss_handler("The Club")
        c_club = _card(Rank.ACE, Suit.CLUBS)
        c_spade = _card(Rank.ACE, Suit.SPADES)
        state = _state(hand=[c_club, c_spade])
        boss.debuff_cards(state)
        assert c_club.is_debuffed
        assert not c_spade.is_debuffed

    def test_the_plant_debuffs_face_cards(self) -> None:
        boss = create_boss_handler("The Plant")
        king = _card(Rank.KING, Suit.SPADES)
        two = _card(Rank.TWO, Suit.SPADES)
        state = _state(hand=[king, two])
        boss.debuff_cards(state)
        assert king.is_debuffed
        assert not two.is_debuffed

    def test_the_water_reduces_discards(self) -> None:
        boss = create_boss_handler("The Water")
        state = _state(discards_remaining=3)
        boss.activate(state, EventBus())
        assert state.discards_remaining == 2
        boss.deactivate(state, EventBus())
        assert state.discards_remaining == 3

    def test_chicot_suppresses_boss(self) -> None:
        state = _state(jokers=[_joker("Chicot")])
        assert is_boss_suppressed(state)
        state2 = _state(jokers=[_joker("Joker")])
        assert not is_boss_suppressed(state2)

    def test_create_unknown_boss_returns_base(self) -> None:
        boss = create_boss_handler("Unknown Boss")
        assert isinstance(boss, BossBlindHandler)
        assert boss.is_hand_valid(_state(), [])

    def test_boss_registry_count(self) -> None:
        assert len(BOSS_BLIND_HANDLERS) >= 20
