"""Shop generation, pricing, and reroll logic.

Uses ``SeededRNG`` (from ``rng.py``) to generate deterministic shop
contents.  Same seed always produces the same shop offerings.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from balatro.engine.constants import (
    BOOSTER_PACK_SLOTS,
    JOKER_RARITY_WEIGHTS,
    REROLL_BASE_COST,
)
from balatro.engine.models import (
    GameState,
    JokerCard,
    JokerRarity,
    PlanetCard,
    TarotCard,
    Voucher,
)
from balatro.engine.rng import SeededRNG
from balatro.engine.vouchers import get_shop_discount


class ShopItem(BaseModel):
    """A single item for sale in the shop."""

    item_type: str  # "joker", "tarot", "planet", "playing_card"
    name: str
    description: str = ""
    cost: int
    rarity: str = "common"
    sold: bool = False
    data: dict[str, Any] = Field(default_factory=dict)


class ShopState(BaseModel):
    """Complete shop state for a single visit."""

    card_slots: list[ShopItem] = Field(default_factory=list)
    pack_slots: list[ShopItem] = Field(default_factory=list)
    voucher_slot: ShopItem | None = None


# Base costs by item type
_BASE_JOKER_COSTS: dict[str, int] = {
    "COMMON": 4,
    "UNCOMMON": 6,
    "RARE": 8,
    "LEGENDARY": 20,
}

_ITEM_TYPE_WEIGHTS: dict[str, float] = {
    "joker": 0.60,
    "tarot": 0.25,
    "planet": 0.15,
}

_PACK_TYPES: list[str] = [
    "Arcana Pack", "Celestial Pack", "Standard Pack",
    "Buffoon Pack", "Spectral Pack",
]

_JOKER_NAMES_BY_RARITY: dict[str, list[str]] = {
    "COMMON": [
        "Joker", "Greedy Joker", "Lusty Joker", "Wrathful Joker",
        "Gluttonous Joker", "Jolly Joker", "Zany Joker", "Mad Joker",
        "Crazy Joker", "Droll Joker", "Sly Joker", "Wily Joker",
        "Clever Joker", "Devious Joker", "Crafty Joker", "Half Joker",
        "Banner", "Mystic Summit", "Misprint", "Raised Fist",
        "Scary Face", "Abstract Joker", "Even Steven", "Odd Todd",
        "Scholar", "Supernova", "Ride the Bus", "Runner", "Ice Cream",
        "Blue Joker", "Green Joker", "Smiley Face", "Walkie Talkie",
        "Photograph", "Gros Michel", "Splash", "Popcorn", "Square Joker",
        "Swashbuckler", "Hanging Chad", "Reserved Parking", "Mail-In Rebate",
        "Faceless Joker", "Hallucination", "Fortune Teller", "Juggler",
        "Drunkard", "Golden Joker", "Riff-Raff", "Superposition",
        "To Do List", "Cavendish", "Red Card", "Shoot the Moon",
        "Stuntman", "Business Card", "Delayed Gratification", "Egg",
        "Chaos the Clown", "Credit Card", "Golden Ticket",
    ],
    "UNCOMMON": [
        "Joker Stencil", "Four Fingers", "Mime", "Ceremonial Dagger",
        "Marble Joker", "Loyalty Card", "8 Ball", "Dusk", "Fibonacci",
        "Steel Joker", "Hack", "Pareidolia", "Blackboard", "Sixth Sense",
        "Constellation", "Hiker", "Space Joker", "Burglar", "Vampire",
        "Shortcut", "Hologram", "Cloud 9", "Rocket", "Midas Mask",
        "Luchador", "Gift Card", "Turtle Bean", "Erosion", "To the Moon",
        "Stone Joker", "Lucky Cat", "Bull", "Diet Cola", "Trading Card",
        "Flash Card", "Spare Trousers", "Ramen", "Seltzer", "Castle",
        "Card Sharp", "Madness", "Seeing Double", "Matador", "Acrobat",
        "Sock and Buskin", "Troubadour", "Certificate", "Smeared Joker",
        "Throwback", "Rough Gem", "Bloodstone", "Arrowhead", "Onyx Agate",
        "Glass Joker", "Showman", "Flower Pot", "Oops! All 6s",
        "The Idol", "Satellite", "Cartomancer", "Astronomer", "Bootstraps",
        "Mr. Bones", "Merry Andy",
    ],
    "RARE": [
        "DNA", "Vagabond", "Baron", "Obelisk", "Baseball Card",
        "Ancient Joker", "Campfire", "Hit the Road", "The Duo", "The Trio",
        "The Family", "The Order", "The Tribe", "Wee Joker",
        "Blueprint", "Brainstorm", "Driver's License", "Burnt Joker",
        "Invisible Joker", "Stuntman",
    ],
    "LEGENDARY": [
        "Canio", "Triboulet", "Yorick", "Chicot", "Perkeo",
    ],
}

_TAROT_NAMES: list[str] = [
    "The Fool", "The Magician", "The High Priestess", "The Empress",
    "The Emperor", "The Hierophant", "The Lovers", "The Chariot",
    "Justice", "The Hermit", "Wheel of Fortune", "Strength",
    "The Hanged Man", "Death", "Temperance", "The Devil",
    "The Tower", "The Star", "The Moon", "The Sun", "Judgement",
    "The World",
]

_PLANET_NAMES: list[str] = [
    "Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn",
    "Uranus", "Neptune", "Pluto", "Planet X", "Ceres", "Eris",
]

_VOUCHER_NAMES: list[str] = [
    "Seed Money", "Money Tree", "Hone", "Glow Up", "Reroll Surplus",
    "Reroll Glut", "Clearance Sale", "Liquidation", "Crystal Ball",
    "Omen Globe", "Grabber", "Nacho Tong", "Wasteful", "Recyclomancy",
    "Paint Brush", "Palette", "Observatory", "Telescope", "Overstock",
    "Overstock Plus", "Antimatter", "Magic Trick", "Illusion",
    "Tarot Merchant", "Tarot Tycoon", "Planet Merchant", "Planet Tycoon",
    "Hieroglyph", "Petroglyph", "Blank",
]


class ShopGenerator:
    """Generates shop contents using seeded RNG."""

    def generate_shop(self, state: GameState, rng: SeededRNG) -> ShopState:
        """Generate shop offerings for the current round."""
        shop = ShopState()
        discount = get_shop_discount(state)

        for _ in range(state.shop_card_slots):
            item = self._generate_shop_item(rng, discount)
            shop.card_slots.append(item)

        for _ in range(BOOSTER_PACK_SLOTS):
            pack = self._generate_booster_pack(rng, discount)
            shop.pack_slots.append(pack)

        shop.voucher_slot = self._generate_voucher(rng, state, discount)
        return shop

    def reroll_shop(
        self,
        state: GameState,
        rng: SeededRNG,
        shop: ShopState,
    ) -> ShopState:
        """Reroll card slots only (packs and voucher stay)."""
        discount = get_shop_discount(state)
        shop.card_slots = []
        for _ in range(state.shop_card_slots):
            item = self._generate_shop_item(rng, discount)
            shop.card_slots.append(item)
        return shop

    def _generate_shop_item(
        self,
        rng: SeededRNG,
        discount: float,
    ) -> ShopItem:
        """Generate a single shop item (Joker, Tarot, or Planet)."""
        item_type = rng.weighted_choice(_ITEM_TYPE_WEIGHTS)

        if item_type == "joker":
            rarity = rng.weighted_choice(JOKER_RARITY_WEIGHTS)
            names = _JOKER_NAMES_BY_RARITY.get(rarity, ["Joker"])
            name = rng.choice(names)
            cost = int(_BASE_JOKER_COSTS.get(rarity, 4) * discount)
            return ShopItem(
                item_type="joker", name=name, cost=cost,
                rarity=rarity.lower(),
            )

        if item_type == "tarot":
            name = rng.choice(_TAROT_NAMES)
            cost = int(3 * discount)
            return ShopItem(
                item_type="tarot", name=name, cost=cost,
            )

        name = rng.choice(_PLANET_NAMES)
        cost = int(3 * discount)
        return ShopItem(
            item_type="planet", name=name, cost=cost,
        )

    def _generate_booster_pack(
        self,
        rng: SeededRNG,
        discount: float,
    ) -> ShopItem:
        """Generate a booster pack."""
        name = rng.choice(_PACK_TYPES)
        cost = int(4 * discount)
        return ShopItem(
            item_type="booster_pack", name=name, cost=cost,
        )

    def _generate_voucher(
        self,
        rng: SeededRNG,
        state: GameState,
        discount: float,
    ) -> ShopItem:
        """Generate the voucher slot."""
        owned = {v.name for v in state.active_vouchers}
        available = [n for n in _VOUCHER_NAMES if n not in owned]
        if not available:
            available = _VOUCHER_NAMES
        name = rng.choice(available)
        cost = int(10 * discount)
        return ShopItem(
            item_type="voucher", name=name, cost=cost,
        )
