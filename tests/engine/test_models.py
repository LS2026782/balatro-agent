"""Tests for core data models and type system (Phase 1).

Validates:
- All enums have correct integer values
- Card creation sets base_chips correctly from rank
- is_face_card is True for J, Q, K and False otherwise
- HandLevel computes current_chips and current_mult correctly at levels 1, 2, 5, 10
- GameState initializes with correct defaults
"""

from __future__ import annotations

import pytest

from balatro.engine.models import (
    Blind,
    BlindType,
    Card,
    DeckType,
    Edition,
    Enhancement,
    GamePhase,
    GameState,
    HandLevel,
    HandType,
    JokerCard,
    JokerRarity,
    PlanetCard,
    Rank,
    RANK_ORDER,
    Seal,
    SpectralCard,
    Stake,
    Suit,
    TarotCard,
    Voucher,
)
from balatro.engine.constants import RANK_CHIP_VALUES


# ---------------------------------------------------------------------------
# Enum value tests
# ---------------------------------------------------------------------------


class TestSuitEnum:
    """Suit enum values must match observation encoding."""

    def test_spades(self) -> None:
        assert Suit.SPADES == 0

    def test_hearts(self) -> None:
        assert Suit.HEARTS == 1

    def test_clubs(self) -> None:
        assert Suit.CLUBS == 2

    def test_diamonds(self) -> None:
        assert Suit.DIAMONDS == 3

    def test_member_count(self) -> None:
        assert len(Suit) == 4


class TestRankEnum:
    """Rank enum values must be unique ordinals (2-14)."""

    def test_two(self) -> None:
        assert Rank.TWO == 2

    def test_ten(self) -> None:
        assert Rank.TEN == 10

    def test_jack(self) -> None:
        assert Rank.JACK == 11

    def test_queen(self) -> None:
        assert Rank.QUEEN == 12

    def test_king(self) -> None:
        assert Rank.KING == 13

    def test_ace(self) -> None:
        assert Rank.ACE == 14

    def test_all_unique(self) -> None:
        values = [r.value for r in Rank]
        assert len(values) == len(set(values))

    def test_member_count(self) -> None:
        assert len(Rank) == 13


class TestEnhancementEnum:
    """Enhancement enum values."""

    def test_none(self) -> None:
        assert Enhancement.NONE == 0

    def test_bonus(self) -> None:
        assert Enhancement.BONUS == 1

    def test_lucky(self) -> None:
        assert Enhancement.LUCKY == 8

    def test_member_count(self) -> None:
        assert len(Enhancement) == 9


class TestEditionEnum:
    """Edition enum values."""

    def test_none(self) -> None:
        assert Edition.NONE == 0

    def test_foil(self) -> None:
        assert Edition.FOIL == 1

    def test_negative(self) -> None:
        assert Edition.NEGATIVE == 4

    def test_member_count(self) -> None:
        assert len(Edition) == 5


class TestSealEnum:
    """Seal enum values."""

    def test_none(self) -> None:
        assert Seal.NONE == 0

    def test_gold(self) -> None:
        assert Seal.GOLD == 1

    def test_purple(self) -> None:
        assert Seal.PURPLE == 4

    def test_member_count(self) -> None:
        assert len(Seal) == 5


class TestHandTypeEnum:
    """HandType enum values ordered by base strength."""

    def test_high_card(self) -> None:
        assert HandType.HIGH_CARD == 0

    def test_flush(self) -> None:
        assert HandType.FLUSH == 5

    def test_royal_flush(self) -> None:
        assert HandType.ROYAL_FLUSH == 9

    def test_flush_five(self) -> None:
        assert HandType.FLUSH_FIVE == 12

    def test_member_count(self) -> None:
        assert len(HandType) == 13


class TestGamePhaseEnum:
    """GamePhase enum string values."""

    def test_blind_select(self) -> None:
        assert GamePhase.BLIND_SELECT.value == "blind_select"

    def test_hand(self) -> None:
        assert GamePhase.HAND.value == "hand"

    def test_shop(self) -> None:
        assert GamePhase.SHOP.value == "shop"

    def test_pack_open(self) -> None:
        assert GamePhase.PACK_OPEN.value == "pack_open"

    def test_game_over(self) -> None:
        assert GamePhase.GAME_OVER.value == "game_over"

    def test_member_count(self) -> None:
        assert len(GamePhase) == 5


class TestBlindTypeEnum:
    """BlindType enum values."""

    def test_small(self) -> None:
        assert BlindType.SMALL == 0

    def test_big(self) -> None:
        assert BlindType.BIG == 1

    def test_boss(self) -> None:
        assert BlindType.BOSS == 2

    def test_member_count(self) -> None:
        assert len(BlindType) == 3


class TestDeckTypeEnum:
    """DeckType enum string values."""

    def test_red(self) -> None:
        assert DeckType.RED.value == "red"

    def test_zodiac(self) -> None:
        assert DeckType.ZODIAC.value == "zodiac"

    def test_member_count(self) -> None:
        assert len(DeckType) == 15


class TestStakeEnum:
    """Stake enum values."""

    def test_white(self) -> None:
        assert Stake.WHITE == 0

    def test_gold(self) -> None:
        assert Stake.GOLD == 7

    def test_member_count(self) -> None:
        assert len(Stake) == 8


class TestJokerRarityEnum:
    """JokerRarity enum values."""

    def test_common(self) -> None:
        assert JokerRarity.COMMON == 0

    def test_legendary(self) -> None:
        assert JokerRarity.LEGENDARY == 3

    def test_member_count(self) -> None:
        assert len(JokerRarity) == 4


# ---------------------------------------------------------------------------
# Card model tests
# ---------------------------------------------------------------------------


class TestCard:
    """Card creation and computed fields."""

    @pytest.mark.parametrize(
        "rank, expected_chips",
        [
            (Rank.TWO, 2),
            (Rank.THREE, 3),
            (Rank.FOUR, 4),
            (Rank.FIVE, 5),
            (Rank.SIX, 6),
            (Rank.SEVEN, 7),
            (Rank.EIGHT, 8),
            (Rank.NINE, 9),
            (Rank.TEN, 10),
            (Rank.JACK, 10),
            (Rank.QUEEN, 10),
            (Rank.KING, 10),
            (Rank.ACE, 11),
        ],
    )
    def test_base_chips_from_rank(self, rank: Rank, expected_chips: int) -> None:
        card = Card(rank=rank, suit=Suit.SPADES)
        assert card.base_chips == expected_chips

    @pytest.mark.parametrize(
        "rank, expected_face",
        [
            (Rank.TWO, False),
            (Rank.FIVE, False),
            (Rank.TEN, False),
            (Rank.JACK, True),
            (Rank.QUEEN, True),
            (Rank.KING, True),
            (Rank.ACE, False),
        ],
    )
    def test_is_face_card(self, rank: Rank, expected_face: bool) -> None:
        card = Card(rank=rank, suit=Suit.HEARTS)
        assert card.is_face_card == expected_face

    def test_default_enhancement(self) -> None:
        card = Card(rank=Rank.ACE, suit=Suit.SPADES)
        assert card.enhancement == Enhancement.NONE

    def test_default_edition(self) -> None:
        card = Card(rank=Rank.ACE, suit=Suit.SPADES)
        assert card.edition == Edition.NONE

    def test_default_seal(self) -> None:
        card = Card(rank=Rank.ACE, suit=Suit.SPADES)
        assert card.seal == Seal.NONE

    def test_unique_id(self) -> None:
        c1 = Card(rank=Rank.ACE, suit=Suit.SPADES)
        c2 = Card(rank=Rank.ACE, suit=Suit.SPADES)
        assert c1.id != c2.id

    def test_custom_enhancement(self) -> None:
        card = Card(rank=Rank.FIVE, suit=Suit.DIAMONDS, enhancement=Enhancement.GLASS)
        assert card.enhancement == Enhancement.GLASS


# ---------------------------------------------------------------------------
# HandLevel tests
# ---------------------------------------------------------------------------


class TestHandLevel:
    """HandLevel computed properties at various levels."""

    @pytest.fixture()
    def pair_level(self) -> HandLevel:
        """Pair: base_chips=10, base_mult=2, chips_per_level=15, mult_per_level=1."""
        return HandLevel(
            hand_type=HandType.PAIR,
            base_chips=10,
            base_mult=2,
            chips_per_level=15,
            mult_per_level=1,
        )

    def test_level_1_chips(self, pair_level: HandLevel) -> None:
        assert pair_level.current_chips == 10

    def test_level_1_mult(self, pair_level: HandLevel) -> None:
        assert pair_level.current_mult == 2

    def test_level_2_chips(self, pair_level: HandLevel) -> None:
        pair_level.level = 2
        assert pair_level.current_chips == 25  # 10 + (2-1)*15

    def test_level_2_mult(self, pair_level: HandLevel) -> None:
        pair_level.level = 2
        assert pair_level.current_mult == 3  # 2 + (2-1)*1

    def test_level_5_chips(self, pair_level: HandLevel) -> None:
        pair_level.level = 5
        assert pair_level.current_chips == 70  # 10 + (5-1)*15

    def test_level_5_mult(self, pair_level: HandLevel) -> None:
        pair_level.level = 5
        assert pair_level.current_mult == 6  # 2 + (5-1)*1

    def test_level_10_chips(self, pair_level: HandLevel) -> None:
        pair_level.level = 10
        assert pair_level.current_chips == 145  # 10 + (10-1)*15

    def test_level_10_mult(self, pair_level: HandLevel) -> None:
        pair_level.level = 10
        assert pair_level.current_mult == 11  # 2 + (10-1)*1

    def test_straight_flush_level_5(self) -> None:
        """Verify with a different hand type: Straight Flush."""
        sf = HandLevel(
            hand_type=HandType.STRAIGHT_FLUSH,
            base_chips=100,
            base_mult=8,
            chips_per_level=40,
            mult_per_level=4,
        )
        sf.level = 5
        assert sf.current_chips == 260  # 100 + (5-1)*40
        assert sf.current_mult == 24   # 8 + (5-1)*4


# ---------------------------------------------------------------------------
# GameState default tests
# ---------------------------------------------------------------------------


class TestGameState:
    """GameState initializes with correct defaults."""

    @pytest.fixture()
    def state(self) -> GameState:
        return GameState(deck_type=DeckType.RED)

    def test_default_stake(self, state: GameState) -> None:
        assert state.stake == Stake.WHITE

    def test_default_ante(self, state: GameState) -> None:
        assert state.current_ante == 1

    def test_default_blind(self, state: GameState) -> None:
        assert state.current_blind == BlindType.SMALL

    def test_default_phase(self, state: GameState) -> None:
        assert state.game_phase == GamePhase.BLIND_SELECT

    def test_default_money(self, state: GameState) -> None:
        assert state.money == 4

    def test_default_hands(self, state: GameState) -> None:
        assert state.hands_remaining == 4

    def test_default_discards(self, state: GameState) -> None:
        assert state.discards_remaining == 3

    def test_default_hand_size(self, state: GameState) -> None:
        assert state.hand_size == 8

    def test_default_joker_slots(self, state: GameState) -> None:
        assert state.max_joker_slots == 5

    def test_default_consumable_slots(self, state: GameState) -> None:
        assert state.max_consumable_slots == 2

    def test_default_interest_cap(self, state: GameState) -> None:
        assert state.interest_cap == 5

    def test_default_score(self, state: GameState) -> None:
        assert state.current_score == 0

    def test_empty_deck(self, state: GameState) -> None:
        assert state.full_deck == []

    def test_empty_jokers(self, state: GameState) -> None:
        assert state.jokers == []

    def test_empty_consumables(self, state: GameState) -> None:
        assert state.consumables == []

    def test_no_endless(self, state: GameState) -> None:
        assert state.is_endless is False

    def test_shop_reroll_cost(self, state: GameState) -> None:
        assert state.shop_reroll_cost == 5

    def test_no_boss_effect(self, state: GameState) -> None:
        assert state.active_boss_effect is None


# ---------------------------------------------------------------------------
# RANK_ORDER mapping tests
# ---------------------------------------------------------------------------


class TestRankOrder:
    """Verify RANK_ORDER maps all ranks to correct ordinal values."""

    def test_ace_high(self) -> None:
        assert RANK_ORDER[Rank.ACE] == 14

    def test_king(self) -> None:
        assert RANK_ORDER[Rank.KING] == 13

    def test_two_low(self) -> None:
        assert RANK_ORDER[Rank.TWO] == 2

    def test_all_ranks_present(self) -> None:
        assert len(RANK_ORDER) == 13
        for rank in Rank:
            assert rank in RANK_ORDER


# ---------------------------------------------------------------------------
# RANK_CHIP_VALUES mapping tests
# ---------------------------------------------------------------------------


class TestRankChipValues:
    """Verify chip value mapping for all ranks."""

    def test_number_cards_equal_face_value(self) -> None:
        for r in range(2, 11):
            assert RANK_CHIP_VALUES[r] == r

    def test_jack_chips(self) -> None:
        assert RANK_CHIP_VALUES[Rank.JACK.value] == 10

    def test_queen_chips(self) -> None:
        assert RANK_CHIP_VALUES[Rank.QUEEN.value] == 10

    def test_king_chips(self) -> None:
        assert RANK_CHIP_VALUES[Rank.KING.value] == 10

    def test_ace_chips(self) -> None:
        assert RANK_CHIP_VALUES[Rank.ACE.value] == 11


# ---------------------------------------------------------------------------
# Other model creation tests
# ---------------------------------------------------------------------------


class TestJokerCard:
    """JokerCard basic creation."""

    def test_creation(self) -> None:
        j = JokerCard(
            joker_id=0,
            name="Joker",
            description="A basic Joker",
            rarity=JokerRarity.COMMON,
            cost=2,
        )
        assert j.name == "Joker"
        assert j.rarity == JokerRarity.COMMON
        assert j.edition == Edition.NONE
        assert j.internal_value == 0.0
        assert j.activation_phase == "independent"


class TestConsumables:
    """Consumable model creation."""

    def test_tarot_creation(self) -> None:
        t = TarotCard(tarot_id=0, name="The Fool", description="Copy last Tarot used")
        assert t.cost == 3

    def test_planet_creation(self) -> None:
        p = PlanetCard(
            planet_id=0,
            name="Mercury",
            target_hand=HandType.PAIR,
            chips_add=15,
            mult_add=1,
        )
        assert p.cost == 3
        assert p.target_hand == HandType.PAIR

    def test_spectral_creation(self) -> None:
        s = SpectralCard(spectral_id=0, name="Familiar", description="Destroy a card")
        assert s.cost == 4


class TestVoucher:
    """Voucher model creation."""

    def test_creation(self) -> None:
        v = Voucher(voucher_id=0, name="Overstock", description="Extra shop slot")
        assert v.cost == 10
        assert v.tier == 1
        assert v.is_purchased is False


class TestBlind:
    """Blind model creation."""

    def test_small_blind(self) -> None:
        b = Blind(blind_type=BlindType.SMALL, base_chips_required=300, reward_money=3)
        assert b.boss_blind_id is None
        assert b.is_defeated is False
        assert b.is_skipped is False

    def test_boss_blind(self) -> None:
        b = Blind(
            blind_type=BlindType.BOSS,
            base_chips_required=300,
            reward_money=5,
            boss_blind_id=1,
            boss_effect_name="The Hook",
        )
        assert b.boss_blind_id == 1
        assert b.boss_effect_name == "The Hook"


# -----------------------------------------------------------------------
# Lightweight clone methods
# -----------------------------------------------------------------------

import time


class TestCardClone:
    """Verify Card.clone() produces correct, independent copies."""

    def test_clone_preserves_rank_and_suit(self) -> None:
        c = Card(rank=Rank.ACE, suit=Suit.SPADES)
        cloned = c.clone()
        assert cloned.rank == Rank.ACE
        assert cloned.suit == Suit.SPADES

    def test_clone_gets_new_id(self) -> None:
        c = Card(rank=Rank.KING, suit=Suit.HEARTS)
        cloned = c.clone()
        assert cloned.id != c.id

    def test_clone_preserves_enhancement(self) -> None:
        c = Card(rank=Rank.TEN, suit=Suit.DIAMONDS, enhancement=Enhancement.MULT)
        cloned = c.clone()
        assert cloned.enhancement == Enhancement.MULT

    def test_clone_preserves_edition(self) -> None:
        c = Card(rank=Rank.TWO, suit=Suit.CLUBS, edition=Edition.HOLOGRAPHIC)
        cloned = c.clone()
        assert cloned.edition == Edition.HOLOGRAPHIC

    def test_clone_preserves_seal(self) -> None:
        c = Card(rank=Rank.FIVE, suit=Suit.HEARTS, seal=Seal.GOLD)
        cloned = c.clone()
        assert cloned.seal == Seal.GOLD

    def test_clone_preserves_base_chips(self) -> None:
        c = Card(rank=Rank.ACE, suit=Suit.SPADES)
        cloned = c.clone()
        assert cloned.base_chips == c.base_chips
        assert cloned.base_chips > 0

    def test_clone_preserves_is_face_card(self) -> None:
        king = Card(rank=Rank.KING, suit=Suit.HEARTS)
        assert king.is_face_card is True
        assert king.clone().is_face_card is True

        two = Card(rank=Rank.TWO, suit=Suit.CLUBS)
        assert two.is_face_card is False
        assert two.clone().is_face_card is False

    def test_clone_preserves_debuffed(self) -> None:
        c = Card(rank=Rank.SEVEN, suit=Suit.DIAMONDS, is_debuffed=True)
        cloned = c.clone()
        assert cloned.is_debuffed is True

    def test_clone_is_independent(self) -> None:
        c = Card(rank=Rank.ACE, suit=Suit.SPADES)
        cloned = c.clone()
        cloned.is_debuffed = True
        assert c.is_debuffed is False

    def test_clone_is_valid_card(self) -> None:
        c = Card(rank=Rank.QUEEN, suit=Suit.HEARTS, seal=Seal.RED)
        cloned = c.clone()
        assert isinstance(cloned, Card)
        assert cloned.rank == Rank.QUEEN

    def test_clone_uses_model_construct(self) -> None:
        """clone() uses model_construct internally."""
        import inspect
        source = inspect.getsource(Card.clone)
        code_lines = [
            ln.strip() for ln in source.splitlines()
            if ln.strip() and not ln.strip().startswith(('"""', "'''", "#"))
            and "docstring" not in ln.lower()
        ]
        code_body = "\n".join(code_lines)
        assert "model_construct" in code_body

    def test_clone_throughput(self) -> None:
        """clone() can produce 10k copies without error."""
        c = Card(rank=Rank.ACE, suit=Suit.SPADES, enhancement=Enhancement.BONUS)
        clones = [c.clone() for _ in range(10_000)]
        ids = {cl.id for cl in clones}
        assert len(ids) == 10_000

    def test_no_model_copy_deep_in_engine(self) -> None:
        """Verify model_copy(deep=True) is no longer called in engine code."""
        import inspect
        from balatro.engine import jokers, consumables
        jokers_src = inspect.getsource(jokers)
        consumables_src = inspect.getsource(consumables)
        assert "model_copy(deep=True)" not in jokers_src
        assert "model_copy(deep=True)" not in consumables_src


class TestJokerCardClone:
    """Verify JokerCard.clone() produces correct, independent copies."""

    def _make_joker(self, **kw: object) -> JokerCard:
        defaults = dict(
            joker_id=1,
            name="Joker",
            description="A Joker",
            rarity=JokerRarity.COMMON,
            cost=4,
            sell_value=2,
        )
        defaults.update(kw)
        return JokerCard(**defaults)  # type: ignore[arg-type]

    def test_clone_preserves_fields(self) -> None:
        j = self._make_joker(
            edition=Edition.FOIL, internal_value=5.0,
            activation_phase="on_scored",
        )
        cloned = j.clone()
        assert cloned.joker_id == 1
        assert cloned.name == "Joker"
        assert cloned.edition == Edition.FOIL
        assert cloned.internal_value == 5.0
        assert cloned.activation_phase == "on_scored"
        assert cloned.cost == 4
        assert cloned.sell_value == 2

    def test_clone_gets_new_id(self) -> None:
        j = self._make_joker()
        cloned = j.clone()
        assert cloned.id != j.id

    def test_clone_preserves_debuffed(self) -> None:
        j = self._make_joker(is_debuffed=True)
        assert j.clone().is_debuffed is True

    def test_clone_is_independent(self) -> None:
        j = self._make_joker()
        cloned = j.clone()
        cloned.is_debuffed = True
        assert j.is_debuffed is False

    def test_clone_is_valid_joker_card(self) -> None:
        j = self._make_joker(rarity=JokerRarity.RARE)
        cloned = j.clone()
        assert isinstance(cloned, JokerCard)
        assert cloned.rarity == JokerRarity.RARE

    def test_clone_uses_model_construct(self) -> None:
        """clone() uses model_construct internally."""
        import inspect
        source = inspect.getsource(JokerCard.clone)
        code_lines = [
            ln.strip() for ln in source.splitlines()
            if ln.strip() and not ln.strip().startswith(('"""', "'''", "#"))
        ]
        code_body = "\n".join(code_lines)
        assert "model_construct" in code_body

    def test_clone_throughput(self) -> None:
        """clone() can produce 10k copies without error."""
        j = self._make_joker()
        clones = [j.clone() for _ in range(10_000)]
        ids = {cl.id for cl in clones}
        assert len(ids) == 10_000
