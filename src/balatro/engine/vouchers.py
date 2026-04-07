"""Voucher definitions and permanent run-wide effects.

Vouchers are purchased from the shop and apply permanent modifiers to
``GameState`` fields for the remainder of the run.  Each voucher is
implemented as a handler function registered by name.
"""

from __future__ import annotations

from typing import Any

from balatro.engine.models import GameState, Voucher


_VOUCHER_HANDLERS: dict[str, Any] = {}


def _register_voucher(name: str) -> Any:
    """Decorator to register a voucher handler."""
    def wrapper(fn: Any) -> Any:
        _VOUCHER_HANDLERS[name] = fn
        return fn
    return wrapper


def apply_voucher(voucher: Voucher, state: GameState) -> None:
    """Apply a voucher's permanent effect to *state*.

    Marks the voucher as purchased and adds it to ``active_vouchers``.
    """
    handler = _VOUCHER_HANDLERS.get(voucher.name)
    if handler is not None:
        handler(state)
    voucher.is_purchased = True
    state.active_vouchers.append(voucher)


def has_voucher(state: GameState, name: str) -> bool:
    """Check if a voucher is already active."""
    return any(v.name == name for v in state.active_vouchers)


# ======================================================================
# Economy Vouchers
# ======================================================================


@_register_voucher("Seed Money")
def _voucher_seed_money(state: GameState) -> None:
    """Raise interest cap to $10."""
    state.interest_cap = 10


@_register_voucher("Money Tree")
def _voucher_money_tree(state: GameState) -> None:
    """Raise interest cap to $20 (upgrade of Seed Money)."""
    state.interest_cap = 20


# ======================================================================
# Shop Vouchers
# ======================================================================


@_register_voucher("Hone")
def _voucher_hone(state: GameState) -> None:
    """Foil, Holo, Polychrome appear 2x more often."""


@_register_voucher("Glow Up")
def _voucher_glow_up(state: GameState) -> None:
    """Foil, Holo, Polychrome appear 4x more often (upgrade of Hone)."""


@_register_voucher("Reroll Surplus")
def _voucher_reroll_surplus(state: GameState) -> None:
    """Rerolls cost $3."""
    state.shop_reroll_cost = 3


@_register_voucher("Reroll Glut")
def _voucher_reroll_glut(state: GameState) -> None:
    """Rerolls cost $2 (upgrade of Reroll Surplus)."""
    state.shop_reroll_cost = 2


@_register_voucher("Clearance Sale")
def _voucher_clearance_sale(state: GameState) -> None:
    """All shop items 25% off. Tracked via active_vouchers list."""


@_register_voucher("Liquidation")
def _voucher_liquidation(state: GameState) -> None:
    """All shop items 50% off (upgrade of Clearance Sale)."""


# ======================================================================
# Card Vouchers
# ======================================================================


@_register_voucher("Crystal Ball")
def _voucher_crystal_ball(state: GameState) -> None:
    """+1 consumable slot."""
    state.max_consumable_slots += 1


@_register_voucher("Omen Globe")
def _voucher_omen_globe(state: GameState) -> None:
    """Spectral cards can appear in Arcana packs (upgrade of Crystal Ball)."""


# ======================================================================
# Game Modifier Vouchers
# ======================================================================


@_register_voucher("Grabber")
def _voucher_grabber(state: GameState) -> None:
    """+1 hand per round."""
    state.hands_remaining += 1


@_register_voucher("Nacho Tong")
def _voucher_nacho_tong(state: GameState) -> None:
    """+1 hand per round (upgrade of Grabber, total +2)."""
    state.hands_remaining += 1


@_register_voucher("Wasteful")
def _voucher_wasteful(state: GameState) -> None:
    """+1 discard per round."""
    state.discards_remaining += 1


@_register_voucher("Recyclomancy")
def _voucher_recyclomancy(state: GameState) -> None:
    """+1 discard per round (upgrade of Wasteful, total +2)."""
    state.discards_remaining += 1


@_register_voucher("Paint Brush")
def _voucher_paint_brush(state: GameState) -> None:
    """+1 hand size."""
    state.hand_size += 1


@_register_voucher("Palette")
def _voucher_palette(state: GameState) -> None:
    """+1 hand size (upgrade of Paint Brush, total +2)."""
    state.hand_size += 1


# ======================================================================
# Scoring Vouchers
# ======================================================================


@_register_voucher("Observatory")
def _voucher_observatory(state: GameState) -> None:
    """Planet cards in consumable slots give x1.5 Mult for matching hand."""


@_register_voucher("Telescope")
def _voucher_telescope(state: GameState) -> None:
    """First Celestial Pack always contains most played hand type Planet."""


# ======================================================================
# Additional Vouchers (Overstock, Blank, Magic Trick, etc.)
# ======================================================================


@_register_voucher("Overstock")
def _voucher_overstock(state: GameState) -> None:
    """+1 card slot in the shop."""


@_register_voucher("Overstock Plus")
def _voucher_overstock_plus(state: GameState) -> None:
    """+1 card slot in the shop (upgrade)."""


@_register_voucher("Blank")
def _voucher_blank(state: GameState) -> None:
    """Placeholder blank voucher."""


@_register_voucher("Antimatter")
def _voucher_antimatter(state: GameState) -> None:
    """+1 Joker slot."""
    state.max_joker_slots += 1


@_register_voucher("Magic Trick")
def _voucher_magic_trick(state: GameState) -> None:
    """Playing cards can appear in the shop."""


@_register_voucher("Illusion")
def _voucher_illusion(state: GameState) -> None:
    """Playing cards in shop can have enhancements, editions, and seals."""


@_register_voucher("Hieroglyph")
def _voucher_hieroglyph(state: GameState) -> None:
    """-1 Ante, -1 hand each round."""


@_register_voucher("Petroglyph")
def _voucher_petroglyph(state: GameState) -> None:
    """-1 Ante, -1 discard each round."""


@_register_voucher("Tarot Merchant")
def _voucher_tarot_merchant(state: GameState) -> None:
    """Tarot cards appear 2x more frequently in the shop."""


@_register_voucher("Tarot Tycoon")
def _voucher_tarot_tycoon(state: GameState) -> None:
    """Tarot cards appear 4x more frequently (upgrade)."""


@_register_voucher("Planet Merchant")
def _voucher_planet_merchant(state: GameState) -> None:
    """Planet cards appear 2x more frequently in the shop."""


@_register_voucher("Planet Tycoon")
def _voucher_planet_tycoon(state: GameState) -> None:
    """Planet cards appear 4x more frequently (upgrade)."""


def get_shop_discount(state: GameState) -> float:
    """Return the shop discount multiplier based on active vouchers."""
    if has_voucher(state, "Liquidation"):
        return 0.50
    if has_voucher(state, "Clearance Sale"):
        return 0.75
    return 1.0
