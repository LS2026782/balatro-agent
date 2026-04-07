"""Main game loop orchestration and phase transitions.

Orchestrates a complete Balatro run from initialization through completion,
providing the step-based interface that the Gymnasium environment calls.
"""

from __future__ import annotations

from typing import Any

from balatro.engine.constants import HAND_BASE_VALUES, MAX_CARDS_PLAYED
from balatro.engine.deck import DeckBuilder, DeckModifiers, apply_modifiers
from balatro.engine.events import EventBus, EventType
from balatro.engine.models import (
    BlindType,
    Card,
    DeckType,
    GamePhase,
    GameState,
    HandLevel,
    HandType,
    Rank,
    Stake,
    Suit,
)
from balatro.engine.rng import SeededRNG
from balatro.engine.shop import ShopGenerator, ShopState
from balatro.engine.state import ActionResult, GameStateManager


class GameLoop:
    """Orchestrates a complete Balatro run from start to finish."""

    def __init__(
        self,
        deck_type: DeckType,
        seed: int,
        stake: Stake = Stake.WHITE,
    ) -> None:
        self.event_bus = EventBus()
        state = GameState(deck_type=deck_type, stake=stake, seed=seed)
        self.state_manager = GameStateManager(state, self.event_bus)

        self._master_rng = SeededRNG(seed)
        self._rng_deck_shuffle = self._master_rng.fork("deck_shuffle")
        self._rng_shop = self._master_rng.fork("shop_generation")
        self._rng_pack = self._master_rng.fork("pack_contents")
        self._rng_boss = self._master_rng.fork("boss_blind_selection")
        self._rng_lucky = self._master_rng.fork("lucky_card")
        self._rng_glass = self._master_rng.fork("glass_card")

        self._shop_generator = ShopGenerator()
        self._current_shop: ShopState | None = None

    @property
    def rng_deck_shuffle(self) -> SeededRNG:
        """Forked RNG for deck shuffling."""
        return self._rng_deck_shuffle

    @property
    def rng_shop(self) -> SeededRNG:
        """Forked RNG for shop generation."""
        return self._rng_shop

    @property
    def rng_pack(self) -> SeededRNG:
        """Forked RNG for pack contents."""
        return self._rng_pack

    @property
    def rng_boss(self) -> SeededRNG:
        """Forked RNG for boss blind selection."""
        return self._rng_boss

    @property
    def rng_lucky(self) -> SeededRNG:
        """Forked RNG for Lucky card checks."""
        return self._rng_lucky

    @property
    def rng_glass(self) -> SeededRNG:
        """Forked RNG for Glass card destruction checks."""
        return self._rng_glass

    def initialize_run(self) -> GameState:
        """Set up a new run: build deck, apply modifiers, init hand levels."""
        state = self.state_manager.state
        self._build_deck()
        self._init_hand_levels()
        state.game_phase = GamePhase.BLIND_SELECT
        state.current_ante = 1
        state.current_blind = BlindType.SMALL
        self._shuffle_draw_pile()
        return state

    def step(self, action: dict[str, Any]) -> tuple[GameState, float, bool, dict[str, Any]]:
        """Execute one action and return (state, reward, done, info).

        This is the interface the Gymnasium environment will call.
        """
        action_type = action.get("type", "")
        result = self._dispatch_action(action_type, action)

        if result.blind_defeated:
            self._generate_shop()

        state = self.state_manager.state
        done = state.game_phase == GamePhase.GAME_OVER
        reward = float(result.score) if result.score else 0.0

        return state, reward, done, {"result": result}

    def get_legal_actions(self) -> list[dict[str, Any]]:
        """Return all legal actions for the current game phase."""
        state = self.state_manager.state

        if state.game_phase == GamePhase.BLIND_SELECT:
            return self._blind_select_actions()

        if state.game_phase == GamePhase.HAND:
            return self._hand_phase_actions()

        if state.game_phase == GamePhase.SHOP:
            return self._shop_phase_actions()

        return []

    # -------------------------------------------------------------------
    # Action dispatch
    # -------------------------------------------------------------------

    def _dispatch_action(
        self, action_type: str, action: dict[str, Any],
    ) -> ActionResult:
        """Route an action dict to the correct GameStateManager method."""
        if action_type == "select_blind":
            return self.state_manager.select_blind(action.get("action", "play"))
        if action_type == "play_hand":
            return self.state_manager.play_hand(action.get("card_indices", []))
        if action_type == "discard":
            return self.state_manager.discard_cards(action.get("card_indices", []))
        if action_type == "shop":
            shop_action = action.get("shop_action", "exit")
            if shop_action == "reroll":
                return self._handle_shop_reroll()
            return self.state_manager.shop_action(
                shop_action,
                action.get("target_index", 0),
            )
        if action_type == "pack_select":
            return self.state_manager.pack_select(action.get("card_index", 0))
        raise ValueError(f"Unknown action type: {action_type}")

    # -------------------------------------------------------------------
    # Legal action generators
    # -------------------------------------------------------------------

    def _blind_select_actions(self) -> list[dict[str, Any]]:
        """Legal actions during blind selection."""
        state = self.state_manager.state
        actions: list[dict[str, Any]] = [
            {"type": "select_blind", "action": "play"},
        ]
        if state.current_blind != BlindType.BOSS:
            actions.append({"type": "select_blind", "action": "skip"})
        return actions

    def _hand_phase_actions(self) -> list[dict[str, Any]]:
        """Legal actions during the hand phase."""
        state = self.state_manager.state
        actions: list[dict[str, Any]] = []
        max_play = min(len(state.hand), MAX_CARDS_PLAYED)
        for n in range(1, max_play + 1):
            actions.append({"type": "play_hand", "count": n})
        if state.discards_remaining > 0:
            for n in range(1, max_play + 1):
                actions.append({"type": "discard", "count": n})
        return actions

    # -------------------------------------------------------------------
    # Run initialization
    # -------------------------------------------------------------------

    def _build_deck(self) -> None:
        """Build the deck using the DeckBuilder and apply modifiers."""
        builder = DeckBuilder()
        rng = self._rng_deck_shuffle if self.state_manager.state.deck_type == DeckType.ERRATIC else None
        cards, mods = builder.build_deck(
            self.state_manager.state.deck_type, rng=rng,
        )
        state = self.state_manager.state
        state.full_deck = cards
        state.draw_pile = list(cards)
        state.starting_deck_size = len(cards)
        apply_modifiers(mods, state)

    def _shuffle_draw_pile(self) -> None:
        """Shuffle the draw pile using the deck-shuffle RNG fork."""
        self._rng_deck_shuffle.shuffle(self.state_manager.state.draw_pile)

    def _init_hand_levels(self) -> None:
        """Initialize all hand levels from base values in constants."""
        levels: dict[HandType, HandLevel] = {}
        for ht in HandType:
            base_chips, base_mult, chips_per_lvl, mult_per_lvl = HAND_BASE_VALUES[ht.name]
            levels[ht] = HandLevel(
                hand_type=ht,
                base_chips=base_chips,
                base_mult=base_mult,
                chips_per_level=chips_per_lvl,
                mult_per_level=mult_per_lvl,
            )
        self.state_manager.state.hand_levels = levels

    # -------------------------------------------------------------------
    # Round lifecycle (delegate to state manager)
    # -------------------------------------------------------------------

    def _advance_ante(self) -> None:
        """Move to next ante after defeating boss blind."""
        self.state_manager._advance_ante()

    def _deal_hand(self) -> None:
        """Draw cards from draw pile to fill hand to hand_size."""
        self.state_manager._deal_hand()

    def _setup_blind(self, blind_type: BlindType) -> None:
        """Configure a blind: set target score, apply boss effects."""
        self.state_manager.state.current_blind = blind_type
        self.state_manager._setup_blind()

    def _end_round(self) -> None:
        """Process end-of-round: calculate money, interest, reset draw pile."""
        self.state_manager._end_round()

    def _handle_shop_reroll(self) -> ActionResult:
        """Reroll the shop card slots, deducting cost or free rerolls."""
        state = self.state_manager.state
        assert state.game_phase == GamePhase.SHOP, (
            f"Cannot reroll outside shop phase (phase={state.game_phase})"
        )

        if state.free_rerolls > 0:
            state.free_rerolls -= 1
        elif state.money >= state.shop_reroll_cost:
            state.money -= state.shop_reroll_cost
        else:
            self.state_manager._record_action(
                "shop_action", {"action_type": "reroll", "success": False},
            )
            return ActionResult(
                success=False, message="Cannot afford reroll",
            )

        if self._current_shop is not None:
            self._current_shop = self._shop_generator.reroll_shop(
                state, self._rng_shop, self._current_shop,
            )
            state.shop_slots = list(self._current_shop.card_slots)

        self.event_bus.emit(EventType.SHOP_REROLLED, state=state)
        self.state_manager._record_action(
            "shop_action", {"action_type": "reroll"},
        )
        return ActionResult(success=True, message="Shop rerolled")

    def _shop_phase_actions(self) -> list[dict[str, Any]]:
        """Legal actions during the shop phase."""
        state = self.state_manager.state
        actions: list[dict[str, Any]] = [
            {"type": "shop", "shop_action": "exit"},
        ]
        for i in range(len(state.shop_slots)):
            actions.append({
                "type": "shop", "shop_action": "buy", "target_index": i,
            })
        for i in range(len(state.jokers)):
            actions.append({
                "type": "shop", "shop_action": "sell", "target_index": i,
            })
        if state.money >= state.shop_reroll_cost or state.free_rerolls > 0:
            actions.append({"type": "shop", "shop_action": "reroll"})
        return actions

    def _generate_shop(self) -> None:
        """Generate shop offerings using the shop-generation RNG fork."""
        state = self.state_manager.state
        self._current_shop = self._shop_generator.generate_shop(
            state, self._rng_shop,
        )
        state.shop_slots = list(self._current_shop.card_slots)
        self.event_bus.emit(EventType.SHOP_ENTERED, state=state)
