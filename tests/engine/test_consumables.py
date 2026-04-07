"""Tests for consumables (Tarot, Planet, Spectral), vouchers, and tags."""

from __future__ import annotations

import pytest

from balatro.engine.constants import HAND_BASE_VALUES
from balatro.engine.consumables import (
    PLANET_HAND_MAP,
    apply_planet,
    apply_spectral,
    apply_tarot,
    make_planet,
)
from balatro.engine.models import (
    Card,
    DeckType,
    Edition,
    Enhancement,
    GameState,
    HandLevel,
    HandType,
    JokerCard,
    JokerRarity,
    PlanetCard,
    Rank,
    Seal,
    SpectralCard,
    Suit,
    TarotCard,
    Voucher,
)
from balatro.engine.tags import Tag, apply_tag, make_tag
from balatro.engine.vouchers import apply_voucher, get_shop_discount, has_voucher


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


def _tarot(name: str) -> TarotCard:
    return TarotCard(tarot_id=0, name=name, description="")


def _spectral(name: str) -> SpectralCard:
    return SpectralCard(spectral_id=0, name=name, description="")


def _voucher(name: str) -> Voucher:
    return Voucher(voucher_id=0, name=name, description="")


# ===========================================================================
# Planet Card Tests
# ===========================================================================


class TestPlanetCards:
    """Verify Planet cards increment hand levels correctly."""

    def test_mercury_levels_pair(self) -> None:
        state = _state()
        hl = state.hand_levels[HandType.PAIR]
        orig_level = hl.level
        orig_chips = hl.current_chips
        orig_mult = hl.current_mult
        planet = make_planet("Mercury")
        apply_planet(planet, state)
        assert hl.level == orig_level + 1
        assert hl.current_chips == orig_chips + hl.chips_per_level
        assert hl.current_mult == orig_mult + hl.mult_per_level

    def test_saturn_levels_straight(self) -> None:
        state = _state()
        hl = state.hand_levels[HandType.STRAIGHT]
        planet = make_planet("Saturn")
        apply_planet(planet, state)
        assert hl.level == 2
        assert hl.current_chips == 30 + 30  # base + 1*cpl
        assert hl.current_mult == 4 + 3

    def test_pluto_levels_high_card(self) -> None:
        state = _state()
        hl = state.hand_levels[HandType.HIGH_CARD]
        planet = make_planet("Pluto")
        apply_planet(planet, state)
        apply_planet(planet, state)
        assert hl.level == 3
        assert hl.current_chips == 5 + 2 * 10
        assert hl.current_mult == 1 + 2 * 1

    def test_planet_x_five_of_a_kind(self) -> None:
        state = _state()
        hl = state.hand_levels[HandType.FIVE_OF_A_KIND]
        planet = make_planet("Planet X")
        apply_planet(planet, state)
        assert hl.level == 2

    def test_ceres_flush_house(self) -> None:
        state = _state()
        hl = state.hand_levels[HandType.FLUSH_HOUSE]
        planet = make_planet("Ceres")
        apply_planet(planet, state)
        assert hl.level == 2

    def test_eris_flush_five(self) -> None:
        state = _state()
        hl = state.hand_levels[HandType.FLUSH_FIVE]
        planet = make_planet("Eris")
        apply_planet(planet, state)
        assert hl.level == 2

    def test_all_12_planets_have_valid_hand(self) -> None:
        for name, ht in PLANET_HAND_MAP.items():
            planet = make_planet(name)
            assert planet.target_hand == ht

    def test_jupiter_flush(self) -> None:
        state = _state()
        hl = state.hand_levels[HandType.FLUSH]
        planet = make_planet("Jupiter")
        apply_planet(planet, state)
        assert hl.level == 2
        assert hl.current_chips == 35 + 15
        assert hl.current_mult == 4 + 2

    def test_neptune_straight_flush(self) -> None:
        state = _state()
        hl = state.hand_levels[HandType.STRAIGHT_FLUSH]
        planet = make_planet("Neptune")
        apply_planet(planet, state)
        assert hl.level == 2
        assert hl.current_chips == 100 + 40
        assert hl.current_mult == 8 + 4

    def test_earth_full_house(self) -> None:
        state = _state()
        hl = state.hand_levels[HandType.FULL_HOUSE]
        planet = make_planet("Earth")
        apply_planet(planet, state)
        assert hl.level == 2

    def test_mars_four_of_a_kind(self) -> None:
        state = _state()
        hl = state.hand_levels[HandType.FOUR_OF_A_KIND]
        planet = make_planet("Mars")
        apply_planet(planet, state)
        assert hl.level == 2

    def test_venus_three_of_a_kind(self) -> None:
        state = _state()
        hl = state.hand_levels[HandType.THREE_OF_A_KIND]
        planet = make_planet("Venus")
        apply_planet(planet, state)
        assert hl.level == 2

    def test_uranus_two_pair(self) -> None:
        state = _state()
        hl = state.hand_levels[HandType.TWO_PAIR]
        planet = make_planet("Uranus")
        apply_planet(planet, state)
        assert hl.level == 2


# ===========================================================================
# Tarot Card Tests
# ===========================================================================


class TestTarotCards:
    """Verify Tarot card effects modify state correctly."""

    def test_magician_sets_lucky(self) -> None:
        state = _state()
        c1, c2 = _card(), _card(Rank.KING)
        apply_tarot(_tarot("The Magician"), state, [c1, c2])
        assert c1.enhancement == Enhancement.LUCKY
        assert c2.enhancement == Enhancement.LUCKY

    def test_empress_sets_mult(self) -> None:
        state = _state()
        c1 = _card()
        apply_tarot(_tarot("The Empress"), state, [c1])
        assert c1.enhancement == Enhancement.MULT

    def test_hierophant_sets_bonus(self) -> None:
        state = _state()
        c1, c2 = _card(), _card(Rank.TWO)
        apply_tarot(_tarot("The Hierophant"), state, [c1, c2])
        assert c1.enhancement == Enhancement.BONUS
        assert c2.enhancement == Enhancement.BONUS

    def test_lovers_sets_wild(self) -> None:
        state = _state()
        c1 = _card()
        apply_tarot(_tarot("The Lovers"), state, [c1])
        assert c1.enhancement == Enhancement.WILD

    def test_chariot_sets_steel(self) -> None:
        state = _state()
        c1 = _card()
        apply_tarot(_tarot("The Chariot"), state, [c1])
        assert c1.enhancement == Enhancement.STEEL

    def test_justice_sets_glass(self) -> None:
        state = _state()
        c1 = _card()
        apply_tarot(_tarot("Justice"), state, [c1])
        assert c1.enhancement == Enhancement.GLASS

    def test_devil_sets_gold(self) -> None:
        state = _state()
        c1 = _card()
        apply_tarot(_tarot("The Devil"), state, [c1])
        assert c1.enhancement == Enhancement.GOLD

    def test_tower_sets_stone(self) -> None:
        state = _state()
        c1 = _card()
        apply_tarot(_tarot("The Tower"), state, [c1])
        assert c1.enhancement == Enhancement.STONE

    def test_hermit_doubles_money(self) -> None:
        state = _state(money=15)
        apply_tarot(_tarot("The Hermit"), state)
        assert state.money == 30

    def test_hermit_caps_at_20(self) -> None:
        state = _state(money=25)
        apply_tarot(_tarot("The Hermit"), state)
        assert state.money == 45  # 25 + min(25, 20)

    def test_strength_increases_rank(self) -> None:
        state = _state()
        c1 = _card(Rank.FIVE)
        apply_tarot(_tarot("Strength"), state, [c1])
        assert c1.rank == Rank.SIX

    def test_hanged_man_destroys_cards(self) -> None:
        c1 = _card(Rank.TWO)
        c2 = _card(Rank.THREE)
        c3 = _card(Rank.FOUR)
        state = _state(hand=[c1, c2, c3], full_deck=[c1, c2, c3])
        apply_tarot(_tarot("The Hanged Man"), state, [c1, c2])
        assert len(state.hand) == 1
        assert state.hand[0] is c3
        assert len(state.full_deck) == 1

    def test_death_transforms_card(self) -> None:
        state = _state()
        left = _card(Rank.TWO, Suit.SPADES)
        right = _card(Rank.ACE, Suit.HEARTS)
        apply_tarot(_tarot("Death"), state, [left, right])
        assert left.rank == Rank.ACE
        assert left.suit == Suit.HEARTS

    def test_temperance_gives_money(self) -> None:
        j1 = JokerCard(
            joker_id=0, name="J1", description="",
            rarity=JokerRarity.COMMON, cost=2, sell_value=5,
        )
        j2 = JokerCard(
            joker_id=0, name="J2", description="",
            rarity=JokerRarity.COMMON, cost=2, sell_value=10,
        )
        state = _state(money=0, jokers=[j1, j2])
        apply_tarot(_tarot("Temperance"), state)
        assert state.money == 15

    def test_temperance_caps_at_50(self) -> None:
        jokers = [
            JokerCard(
                joker_id=0, name=f"J{i}", description="",
                rarity=JokerRarity.COMMON, cost=2, sell_value=20,
            ) for i in range(5)
        ]
        state = _state(money=0, jokers=jokers)
        apply_tarot(_tarot("Temperance"), state)
        assert state.money == 50

    def test_star_changes_to_diamond(self) -> None:
        c1 = _card(Rank.ACE, Suit.SPADES)
        c2 = _card(Rank.KING, Suit.HEARTS)
        state = _state()
        apply_tarot(_tarot("The Star"), state, [c1, c2])
        assert c1.suit == Suit.DIAMONDS
        assert c2.suit == Suit.DIAMONDS

    def test_moon_changes_to_club(self) -> None:
        c1 = _card(Rank.ACE, Suit.SPADES)
        state = _state()
        apply_tarot(_tarot("The Moon"), state, [c1])
        assert c1.suit == Suit.CLUBS

    def test_sun_changes_to_heart(self) -> None:
        c1 = _card(Rank.ACE, Suit.SPADES)
        state = _state()
        apply_tarot(_tarot("The Sun"), state, [c1])
        assert c1.suit == Suit.HEARTS

    def test_world_changes_to_spade(self) -> None:
        c1 = _card(Rank.ACE, Suit.HEARTS)
        state = _state()
        apply_tarot(_tarot("The World"), state, [c1])
        assert c1.suit == Suit.SPADES

    def test_judgement_creates_joker(self) -> None:
        state = _state(jokers=[])
        apply_tarot(_tarot("Judgement"), state)
        assert len(state.jokers) == 1


# ===========================================================================
# Spectral Card Tests
# ===========================================================================


class TestSpectralCards:
    """Verify Spectral card effects."""

    def test_talisman_adds_gold_seal(self) -> None:
        c1 = _card()
        state = _state()
        apply_spectral(_spectral("Talisman"), state, [c1])
        assert c1.seal == Seal.GOLD

    def test_trance_adds_blue_seal(self) -> None:
        c1 = _card()
        state = _state()
        apply_spectral(_spectral("Trance"), state, [c1])
        assert c1.seal == Seal.BLUE

    def test_medium_adds_purple_seal(self) -> None:
        c1 = _card()
        state = _state()
        apply_spectral(_spectral("Medium"), state, [c1])
        assert c1.seal == Seal.PURPLE

    def test_wraith_creates_joker_and_zeroes_money(self) -> None:
        state = _state(money=50, jokers=[])
        apply_spectral(_spectral("Wraith"), state)
        assert len(state.jokers) == 1
        assert state.jokers[0].rarity == JokerRarity.RARE
        assert state.money == 0

    def test_immolate_destroys_and_gives_money(self) -> None:
        cards = [_card(Rank(r)) for r in range(2, 9)]
        state = _state(money=0, hand=list(cards), full_deck=list(cards))
        apply_spectral(_spectral("Immolate"), state)
        assert len(state.hand) == 2
        assert len(state.full_deck) == 2
        assert state.money == 20

    def test_cryptid_creates_copies(self) -> None:
        c1 = _card(Rank.ACE, Suit.SPADES)
        state = _state(hand=[c1], full_deck=[c1])
        apply_spectral(_spectral("Cryptid"), state, [c1])
        assert len(state.hand) == 3
        assert len(state.full_deck) == 3
        assert all(c.rank == Rank.ACE for c in state.hand)

    def test_hex_polychrome_and_destroy(self) -> None:
        j1 = JokerCard(
            joker_id=0, name="A", description="",
            rarity=JokerRarity.COMMON, cost=2,
        )
        j2 = JokerCard(
            joker_id=0, name="B", description="",
            rarity=JokerRarity.COMMON, cost=2,
        )
        state = _state(jokers=[j1, j2])
        apply_spectral(_spectral("Hex"), state)
        assert len(state.jokers) == 1
        assert state.jokers[0].edition == Edition.POLYCHROME

    def test_black_hole_upgrades_all(self) -> None:
        state = _state()
        apply_spectral(_spectral("Black Hole"), state)
        for ht in HandType:
            assert state.hand_levels[ht].level == 2

    def test_soul_creates_legendary(self) -> None:
        state = _state(jokers=[])
        apply_spectral(_spectral("The Soul"), state)
        assert len(state.jokers) == 1
        assert state.jokers[0].rarity == JokerRarity.LEGENDARY

    def test_ouija_reduces_hand_size(self) -> None:
        c1 = _card(Rank.ACE)
        state = _state(hand=[c1], hand_size=8)
        apply_spectral(_spectral("Ouija"), state)
        assert state.hand_size == 7


# ===========================================================================
# Voucher Tests
# ===========================================================================


class TestVouchers:
    """Verify vouchers correctly alter GameState fields."""

    def test_seed_money_raises_cap(self) -> None:
        state = _state()
        apply_voucher(_voucher("Seed Money"), state)
        assert state.interest_cap == 10

    def test_money_tree_raises_cap(self) -> None:
        state = _state()
        apply_voucher(_voucher("Money Tree"), state)
        assert state.interest_cap == 20

    def test_reroll_surplus_sets_cost(self) -> None:
        state = _state()
        apply_voucher(_voucher("Reroll Surplus"), state)
        assert state.shop_reroll_cost == 3

    def test_reroll_glut_sets_cost(self) -> None:
        state = _state()
        apply_voucher(_voucher("Reroll Glut"), state)
        assert state.shop_reroll_cost == 2

    def test_crystal_ball_adds_slot(self) -> None:
        state = _state()
        orig = state.max_consumable_slots
        apply_voucher(_voucher("Crystal Ball"), state)
        assert state.max_consumable_slots == orig + 1

    def test_grabber_adds_hand(self) -> None:
        state = _state()
        orig = state.hands_remaining
        apply_voucher(_voucher("Grabber"), state)
        assert state.hands_remaining == orig + 1

    def test_nacho_tong_stacks(self) -> None:
        state = _state()
        orig = state.hands_remaining
        apply_voucher(_voucher("Grabber"), state)
        apply_voucher(_voucher("Nacho Tong"), state)
        assert state.hands_remaining == orig + 2

    def test_wasteful_adds_discard(self) -> None:
        state = _state()
        orig = state.discards_remaining
        apply_voucher(_voucher("Wasteful"), state)
        assert state.discards_remaining == orig + 1

    def test_recyclomancy_stacks(self) -> None:
        state = _state()
        orig = state.discards_remaining
        apply_voucher(_voucher("Wasteful"), state)
        apply_voucher(_voucher("Recyclomancy"), state)
        assert state.discards_remaining == orig + 2

    def test_paint_brush_adds_hand_size(self) -> None:
        state = _state()
        orig = state.hand_size
        apply_voucher(_voucher("Paint Brush"), state)
        assert state.hand_size == orig + 1

    def test_palette_stacks(self) -> None:
        state = _state()
        orig = state.hand_size
        apply_voucher(_voucher("Paint Brush"), state)
        apply_voucher(_voucher("Palette"), state)
        assert state.hand_size == orig + 2

    def test_antimatter_adds_joker_slot(self) -> None:
        state = _state()
        orig = state.max_joker_slots
        apply_voucher(_voucher("Antimatter"), state)
        assert state.max_joker_slots == orig + 1

    def test_voucher_marked_purchased(self) -> None:
        state = _state()
        v = _voucher("Seed Money")
        apply_voucher(v, state)
        assert v.is_purchased
        assert has_voucher(state, "Seed Money")

    def test_clearance_sale_discount(self) -> None:
        state = _state()
        apply_voucher(_voucher("Clearance Sale"), state)
        assert get_shop_discount(state) == 0.75

    def test_liquidation_discount(self) -> None:
        state = _state()
        apply_voucher(_voucher("Liquidation"), state)
        assert get_shop_discount(state) == 0.50

    def test_no_discount_by_default(self) -> None:
        state = _state()
        assert get_shop_discount(state) == 1.0


# ===========================================================================
# Tag Tests
# ===========================================================================


class TestTags:
    """Verify tag effects."""

    def test_economy_tag_doubles_money(self) -> None:
        state = _state(money=15)
        apply_tag(make_tag("Economy Tag"), state)
        assert state.money == 30

    def test_economy_tag_caps_at_40(self) -> None:
        state = _state(money=35)
        apply_tag(make_tag("Economy Tag"), state)
        assert state.money == 40

    def test_topup_fills_joker_slots(self) -> None:
        state = _state(jokers=[], max_joker_slots=3)
        apply_tag(make_tag("Top-up Tag"), state)
        assert len(state.jokers) == 3

    def test_juggle_tag_adds_hand_size(self) -> None:
        state = _state(hand_size=8)
        apply_tag(make_tag("Juggle Tag"), state)
        assert state.hand_size == 11

    def test_d6_tag_free_rerolls(self) -> None:
        state = _state()
        apply_tag(make_tag("D6 Tag"), state)
        assert state.free_rerolls >= 100

    def test_uncommon_tag_creates_joker(self) -> None:
        state = _state(jokers=[])
        apply_tag(make_tag("Uncommon Tag"), state)
        assert len(state.jokers) == 1
        assert state.jokers[0].rarity == JokerRarity.UNCOMMON

    def test_rare_tag_creates_joker(self) -> None:
        state = _state(jokers=[])
        apply_tag(make_tag("Rare Tag"), state)
        assert len(state.jokers) == 1
        assert state.jokers[0].rarity == JokerRarity.RARE

    def test_tag_marked_triggered(self) -> None:
        state = _state(money=10)
        tag = make_tag("Economy Tag")
        apply_tag(tag, state)
        assert tag.triggered
