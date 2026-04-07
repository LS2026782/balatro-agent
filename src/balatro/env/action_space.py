"""Action space definition and action masking logic.

Structural parameters (slot counts, combo sizes) are loaded from
``config/default.yaml`` (section ``action_space``).  Derived offsets
and the total action count are computed at import time.

Architecture
~~~~~~~~~~~~
The module uses the **ActionDecoder strategy pattern** described in the
audit remediation guide.  Each contiguous block of the discrete action
space is represented by an `ActionRange` dataclass that knows its own
offset, size, and holds encoder/decoder callables.  Offsets are
auto-calculated via a prefix-sum over the registered ranges, eliminating
manual arithmetic.

Decoding dispatches through `bisect` on the pre-computed boundary array
for O(log n) lookup (n = 10 ranges, effectively constant).  Encoding
dispatches through a dict keyed by action-type string for O(1) lookup.

Card-combination indices use a canonical ordering produced by
``itertools.combinations`` over indices ``[0..max_hand_cards-1]``
with k = 1..max_combo_select and are stored in a pre-computed hash map
(``_COMBO_TO_IDX``) for O(1) resolution.

    Offset  Count  Description
    ------  -----  -----------
       0     218   HAND phase — play combinations C(8,1)..C(8,5)
     218     218   HAND phase — discard combinations C(8,1)..C(8,5)
     436       2   BLIND_SELECT — play (436), skip (437)
     438       5   SHOP — buy slot 0..4
     443       5   SHOP — sell joker 0..4
     448       1   SHOP — reroll
     449      20   SHOP — use consumable (2 slots x 10 target combos)
     469      20   SHOP — rearrange jokers (swap pairs)
     489       1   SHOP — exit
     490       5   PACK_OPEN — select card 0..4
     495       1   PACK_OPEN — skip pack

    Total = 496
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Callable

import numpy as np

from balatro.config import cfg
from balatro.engine.models import BlindType, GamePhase, GameState

# -----------------------------------------------------------------------
# Load structural parameters from config
# -----------------------------------------------------------------------

_as = cfg.action_space

_MAX_HAND_CARDS: int = _as.max_hand_cards
_MAX_COMBO_SELECT: int = _as.max_combo_select

# -----------------------------------------------------------------------
# Precompute combination lookup tables (hash map for O(1) resolution)
# -----------------------------------------------------------------------

_COMBO_LIST: list[tuple[int, ...]] = []
_COMBO_TO_IDX: dict[tuple[int, ...], int] = {}

_combo_idx = 0
for k in range(1, _MAX_COMBO_SELECT + 1):
    for combo in combinations(range(_MAX_HAND_CARDS), k):
        _COMBO_LIST.append(combo)
        _COMBO_TO_IDX[combo] = _combo_idx
        _combo_idx += 1

NUM_CARD_COMBOS = len(_COMBO_LIST)  # 218


# -----------------------------------------------------------------------
# ActionRange dataclass — self-describing action block
# -----------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class ActionRange:
    """A contiguous block of the discrete action space.

    ``offset`` is auto-assigned by the registry builder; ``encode`` and
    ``decode`` are strategy callables that translate between action dicts
    and *relative* indices within this range.
    """

    name: str
    count: int
    offset: int
    encode: Callable[[dict[str, Any]], int]
    decode: Callable[[int], dict[str, Any]]


# -----------------------------------------------------------------------
# Per-range encoder/decoder strategies
# -----------------------------------------------------------------------

_SHOP_USE_CONSUMABLE_TARGETS: int = _as.shop_use_consumable_targets


def _encode_play(action: dict[str, Any]) -> int:
    indices = tuple(sorted(action.get("card_indices", [])))
    return _COMBO_TO_IDX.get(indices, 0)


def _decode_play(rel: int) -> dict[str, Any]:
    indices = list(_COMBO_LIST[rel]) if rel < len(_COMBO_LIST) else [0]
    return {"type": "play_hand", "card_indices": indices}


def _encode_discard(action: dict[str, Any]) -> int:
    indices = tuple(sorted(action.get("card_indices", [])))
    return _COMBO_TO_IDX.get(indices, 0)


def _decode_discard(rel: int) -> dict[str, Any]:
    indices = list(_COMBO_LIST[rel]) if rel < len(_COMBO_LIST) else [0]
    return {"type": "discard", "card_indices": indices}


def _encode_blind_select(action: dict[str, Any]) -> int:
    return 0 if action.get("action") == "play" else 1


def _decode_blind_select(rel: int) -> dict[str, Any]:
    return {"type": "select_blind", "action": "play" if rel == 0 else "skip"}


def _encode_shop_buy(action: dict[str, Any]) -> int:
    return action.get("target_index", 0)


def _decode_shop_buy(rel: int) -> dict[str, Any]:
    return {"type": "shop", "shop_action": "buy", "target_index": rel}


def _encode_shop_sell(action: dict[str, Any]) -> int:
    return action.get("target_index", 0)


def _decode_shop_sell(rel: int) -> dict[str, Any]:
    return {"type": "shop", "shop_action": "sell", "target_index": rel}


def _encode_shop_reroll(_action: dict[str, Any]) -> int:
    return 0


def _decode_shop_reroll(_rel: int) -> dict[str, Any]:
    return {"type": "shop", "shop_action": "reroll"}


def _encode_shop_use_consumable(action: dict[str, Any]) -> int:
    slot = action.get("consumable_slot", 0)
    target = action.get("target_index", 0)
    return slot * _SHOP_USE_CONSUMABLE_TARGETS + target


def _decode_shop_use_consumable(rel: int) -> dict[str, Any]:
    slot = rel // _SHOP_USE_CONSUMABLE_TARGETS
    target = rel % _SHOP_USE_CONSUMABLE_TARGETS
    return {
        "type": "shop",
        "shop_action": "use_consumable",
        "consumable_slot": slot,
        "target_index": target,
    }


def _encode_shop_rearrange(action: dict[str, Any]) -> int:
    return action.get("from_pos", 0) * 4 + action.get("to_pos", 0)


def _decode_shop_rearrange(rel: int) -> dict[str, Any]:
    return {
        "type": "shop",
        "shop_action": "rearrange",
        "from_pos": rel // 4,
        "to_pos": rel % 4,
    }


def _encode_shop_exit(_action: dict[str, Any]) -> int:
    return 0


def _decode_shop_exit(_rel: int) -> dict[str, Any]:
    return {"type": "shop", "shop_action": "exit"}


def _encode_pack_select(action: dict[str, Any]) -> int:
    return action.get("card_index", 0)


def _decode_pack_select(rel: int) -> dict[str, Any]:
    return {"type": "pack_select", "card_index": rel}


def _encode_pack_skip(_action: dict[str, Any]) -> int:
    return 0


def _decode_pack_skip(_rel: int) -> dict[str, Any]:
    return {"type": "pack_skip"}


# -----------------------------------------------------------------------
# Registry builder — prefix-sum offset calculation
# -----------------------------------------------------------------------

def _build_ranges() -> list[ActionRange]:
    """Build the action-range registry with auto-calculated offsets."""
    specs: list[tuple[str, int, Callable, Callable]] = [
        ("play", NUM_CARD_COMBOS, _encode_play, _decode_play),
        ("discard", NUM_CARD_COMBOS, _encode_discard, _decode_discard),
        (
            "blind_select",
            int(_as.blind_select_count),
            _encode_blind_select,
            _decode_blind_select,
        ),
        ("shop_buy", int(_as.shop_buy_count), _encode_shop_buy, _decode_shop_buy),
        ("shop_sell", int(_as.shop_sell_count), _encode_shop_sell, _decode_shop_sell),
        (
            "shop_reroll",
            int(_as.shop_reroll_count),
            _encode_shop_reroll,
            _decode_shop_reroll,
        ),
        (
            "shop_use_consumable",
            int(_as.shop_use_consumable_slots * _as.shop_use_consumable_targets),
            _encode_shop_use_consumable,
            _decode_shop_use_consumable,
        ),
        (
            "shop_rearrange",
            int(_as.shop_rearrange_count),
            _encode_shop_rearrange,
            _decode_shop_rearrange,
        ),
        (
            "shop_exit",
            int(_as.shop_exit_count),
            _encode_shop_exit,
            _decode_shop_exit,
        ),
        (
            "pack_select",
            int(_as.pack_select_count),
            _encode_pack_select,
            _decode_pack_select,
        ),
        (
            "pack_skip",
            int(_as.pack_skip_count),
            _encode_pack_skip,
            _decode_pack_skip,
        ),
    ]

    ranges: list[ActionRange] = []
    offset = 0
    for name, count, enc, dec in specs:
        ranges.append(ActionRange(name=name, count=count, offset=offset, encode=enc, decode=dec))
        offset += count
    return ranges


ACTION_RANGES: list[ActionRange] = _build_ranges()
_RANGE_BY_NAME: dict[str, ActionRange] = {r.name: r for r in ACTION_RANGES}

_BOUNDARIES: list[int] = [r.offset for r in ACTION_RANGES]

TOTAL_ACTIONS: int = ACTION_RANGES[-1].offset + ACTION_RANGES[-1].count

# -----------------------------------------------------------------------
# Backward-compatible offset constants (derived from registry)
# -----------------------------------------------------------------------

PLAY_OFFSET: int = _RANGE_BY_NAME["play"].offset
PLAY_COUNT: int = _RANGE_BY_NAME["play"].count

DISCARD_OFFSET: int = _RANGE_BY_NAME["discard"].offset
DISCARD_COUNT: int = _RANGE_BY_NAME["discard"].count

BLIND_SELECT_OFFSET: int = _RANGE_BY_NAME["blind_select"].offset
BLIND_SELECT_COUNT: int = _RANGE_BY_NAME["blind_select"].count

SHOP_BUY_OFFSET: int = _RANGE_BY_NAME["shop_buy"].offset
SHOP_BUY_COUNT: int = _RANGE_BY_NAME["shop_buy"].count

SHOP_SELL_OFFSET: int = _RANGE_BY_NAME["shop_sell"].offset
SHOP_SELL_COUNT: int = _RANGE_BY_NAME["shop_sell"].count

SHOP_REROLL_OFFSET: int = _RANGE_BY_NAME["shop_reroll"].offset
SHOP_REROLL_COUNT: int = _RANGE_BY_NAME["shop_reroll"].count

SHOP_USE_CONSUMABLE_OFFSET: int = _RANGE_BY_NAME["shop_use_consumable"].offset
SHOP_USE_CONSUMABLE_COUNT: int = _RANGE_BY_NAME["shop_use_consumable"].count

SHOP_REARRANGE_OFFSET: int = _RANGE_BY_NAME["shop_rearrange"].offset
SHOP_REARRANGE_COUNT: int = _RANGE_BY_NAME["shop_rearrange"].count

SHOP_EXIT_OFFSET: int = _RANGE_BY_NAME["shop_exit"].offset
SHOP_EXIT_COUNT: int = _RANGE_BY_NAME["shop_exit"].count

PACK_SELECT_OFFSET: int = _RANGE_BY_NAME["pack_select"].offset
PACK_SELECT_COUNT: int = _RANGE_BY_NAME["pack_select"].count

PACK_SKIP_OFFSET: int = _RANGE_BY_NAME["pack_skip"].offset
PACK_SKIP_COUNT: int = _RANGE_BY_NAME["pack_skip"].count

_MAX_JOKER_SLOTS: int = _as.max_joker_slots
_MAX_CONSUMABLE_SLOTS: int = _as.max_consumable_slots


# -----------------------------------------------------------------------
# Encoder dispatch table — action type string → (range, sub-router)
# -----------------------------------------------------------------------

def _route_shop(action: dict[str, Any]) -> int:
    """Route a shop action to the correct range and return absolute index."""
    sub = action.get("shop_action", "exit")
    _SHOP_ROUTES: dict[str, str] = {
        "buy": "shop_buy",
        "sell": "shop_sell",
        "reroll": "shop_reroll",
        "use_consumable": "shop_use_consumable",
        "rearrange": "shop_rearrange",
        "exit": "shop_exit",
    }
    range_name = _SHOP_ROUTES.get(sub, "shop_exit")
    r = _RANGE_BY_NAME[range_name]
    return r.offset + r.encode(action)


_ENCODER_DISPATCH: dict[str, Callable[[dict[str, Any]], int]] = {
    "play_hand": lambda a: _RANGE_BY_NAME["play"].offset + _RANGE_BY_NAME["play"].encode(a),
    "discard": lambda a: _RANGE_BY_NAME["discard"].offset + _RANGE_BY_NAME["discard"].encode(a),
    "select_blind": lambda a: _RANGE_BY_NAME["blind_select"].offset + _RANGE_BY_NAME["blind_select"].encode(a),
    "shop": _route_shop,
    "pack_select": lambda a: _RANGE_BY_NAME["pack_select"].offset + _RANGE_BY_NAME["pack_select"].encode(a),
    "pack_skip": lambda a: _RANGE_BY_NAME["pack_skip"].offset + _RANGE_BY_NAME["pack_skip"].encode(a),
}


# -----------------------------------------------------------------------
# Encoding:  engine action dict  →  action index
# -----------------------------------------------------------------------

def encode_action(action: dict[str, Any]) -> int:
    """Convert an engine action dictionary to its discrete index.

    Dispatches via a dict keyed by action type for O(1) routing.
    """
    encoder = _ENCODER_DISPATCH.get(action.get("type", ""))
    if encoder is None:
        return 0
    return encoder(action)


# -----------------------------------------------------------------------
# Decoding:  action index  →  engine action dict
# -----------------------------------------------------------------------

def decode_action(action_idx: int) -> dict[str, Any]:
    """Convert a discrete action index to an engine action dictionary.

    Uses ``bisect`` on the pre-computed boundary array for O(log n)
    dispatch (n = 11 ranges, effectively constant).
    """
    if action_idx < 0 or action_idx >= TOTAL_ACTIONS:
        return {"type": "shop", "shop_action": "exit"}

    pos = bisect.bisect_right(_BOUNDARIES, action_idx) - 1
    r = ACTION_RANGES[pos]
    return r.decode(action_idx - r.offset)


# -----------------------------------------------------------------------
# Action mask
# -----------------------------------------------------------------------


def compute_action_mask(state: GameState) -> np.ndarray:
    """Return a binary mask of shape ``(TOTAL_ACTIONS,)`` — 1 = legal."""
    mask = np.zeros(TOTAL_ACTIONS, dtype=np.int8)

    if state.game_phase == GamePhase.HAND:
        _mask_hand_phase(mask, state)

    elif state.game_phase == GamePhase.BLIND_SELECT:
        _mask_blind_select(mask, state)

    elif state.game_phase == GamePhase.SHOP:
        _mask_shop_phase(mask, state)

    elif state.game_phase == GamePhase.PACK_OPEN:
        _mask_pack_phase(mask, state)

    return mask


def _mask_hand_phase(mask: np.ndarray, state: GameState) -> None:
    """Enable legal play/discard actions based on current hand size."""
    n_cards = len(state.hand)
    for combo_idx, combo in enumerate(_COMBO_LIST):
        if max(combo) < n_cards:
            mask[PLAY_OFFSET + combo_idx] = 1
            if state.discards_remaining > 0:
                mask[DISCARD_OFFSET + combo_idx] = 1


def _mask_blind_select(mask: np.ndarray, state: GameState) -> None:
    """Enable play-blind; enable skip for small/big only."""
    mask[BLIND_SELECT_OFFSET] = 1  # play
    if state.current_blind != BlindType.BOSS:
        mask[BLIND_SELECT_OFFSET + 1] = 1  # skip


def _mask_shop_phase(mask: np.ndarray, state: GameState) -> None:
    """Enable shop actions: buy, sell, reroll, use consumable, rearrange, exit."""
    mask[SHOP_EXIT_OFFSET] = 1

    for i in range(min(len(state.shop_slots), SHOP_BUY_COUNT)):
        item = state.shop_slots[i]
        cost = getattr(item, "cost", 0)
        if state.money < cost:
            continue
        if getattr(item, "item_type", "") == "joker":
            if len(state.jokers) >= state.max_joker_slots:
                continue
        mask[SHOP_BUY_OFFSET + i] = 1

    for i in range(min(len(state.jokers), SHOP_SELL_COUNT)):
        mask[SHOP_SELL_OFFSET + i] = 1

    if state.money >= state.shop_reroll_cost or state.free_rerolls > 0:
        mask[SHOP_REROLL_OFFSET] = 1

    for slot_idx in range(
        min(len(state.consumables), _MAX_CONSUMABLE_SLOTS),
    ):
        mask[
            SHOP_USE_CONSUMABLE_OFFSET
            + slot_idx * _SHOP_USE_CONSUMABLE_TARGETS
        ] = 1

    # Rearrange actions intentionally disabled — they provide no scoring
    # benefit and create infinite swap loops during training.


def _mask_pack_phase(mask: np.ndarray, state: GameState) -> None:
    """Enable pack-select or skip."""
    mask[PACK_SKIP_OFFSET] = 1
    for i in range(min(5, PACK_SELECT_COUNT)):
        mask[PACK_SELECT_OFFSET + i] = 1


# -----------------------------------------------------------------------
# Factored tactical action space
# -----------------------------------------------------------------------

MAX_CARD_SLOTS: int = _MAX_HAND_CARDS  # 8


@dataclass(frozen=True, slots=True)
class FactoredTacticalAction:
    """A HAND-phase action represented as card selections + play/discard.

    Attributes
    ----------
    card_mask:
        Length-8 binary list — 1 means the card at that slot is selected.
    mode:
        0 = play the selected cards, 1 = discard the selected cards.
    """

    card_mask: list[int]
    mode: int  # 0 = play, 1 = discard


def validate_factored_tactical(
    card_mask: list[int], hand_size: int,
) -> bool:
    """Check that a factored tactical action is legal.

    Returns ``True`` iff: at least 1 card selected, at most 5 selected,
    and no selected index is >= ``hand_size``.
    """
    selected = [i for i, v in enumerate(card_mask) if v]
    if len(selected) < 1 or len(selected) > _MAX_COMBO_SELECT:
        return False
    if any(i >= hand_size for i in selected):
        return False
    return True


def decode_factored_tactical(
    card_mask: list[int], mode: int,
) -> dict[str, Any]:
    """Convert a factored tactical action to an engine action dict."""
    indices = sorted(i for i, v in enumerate(card_mask) if v)
    if mode == 0:
        return {"type": "play_hand", "card_indices": indices}
    return {"type": "discard", "card_indices": indices}


def factored_to_flat_index(
    card_mask: list[int], mode: int,
) -> int:
    """Map a factored tactical action to the legacy 496-action flat index.

    Returns the index into the existing discrete action space so the
    environment's ``step()`` function can process it unchanged.
    """
    indices = tuple(sorted(i for i, v in enumerate(card_mask) if v))
    if not indices:
        return PLAY_OFFSET
    combo_idx = _COMBO_TO_IDX.get(indices)
    if combo_idx is None:
        return PLAY_OFFSET
    if mode == 0:
        return PLAY_OFFSET + combo_idx
    return DISCARD_OFFSET + combo_idx
