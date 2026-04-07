"""Competitive tier rankings for all 150 Jokers.

Scores are on a 1–10 scale reflecting the Balatro competitive meta:
  S-Tier (9–10): Run-defining, always take.
  A-Tier (7–8):  Very strong, run-accelerating.
  B-Tier (5–6):  Solid role-players.
  C-Tier (3–4):  Situational or early-game only.
  D-Tier (1–2):  Generally weak or actively harmful.

Helper functions ``get_joker_tier_score`` and ``is_multiplicative_joker``
are used by the strategic agent for decision-making.  They are
**not** used in the reward shaper's potential function (which relies
exclusively on objective progression metrics — see
AUDIT_REMEDIATION_GUIDE.md).
"""

from __future__ import annotations

# ------------------------------------------------------------------
# Multiplicative Jokers (xMult sources — highest strategic value)
# ------------------------------------------------------------------

MULTIPLICATIVE_JOKERS: frozenset[str] = frozenset([
    "Blackboard", "The Duo", "The Trio", "The Family", "The Order",
    "The Tribe", "Steel Joker", "Glass Joker", "Joker Stencil",
    "Seeing Double", "Flower Pot", "Card Sharp", "Madness",
    "Campfire", "Lucky Cat", "Throwback", "Driver's License",
    "Canio", "Yorick", "Photograph", "Baron", "Triboulet",
    "Bloodstone", "Acrobat",
])

# ------------------------------------------------------------------
# Tier scores for all 150 Jokers
# ------------------------------------------------------------------

JOKER_TIER_SCORES: dict[str, float] = {
    # ============================================================
    # S-Tier (9-10): Run-defining
    # ============================================================
    "Blueprint": 10.0,
    "Brainstorm": 9.5,
    "Perkeo": 9.5,
    "Triboulet": 9.5,
    "Baron": 9.0,
    "The Idol": 9.0,
    "Hologram": 9.0,
    "Obelisk": 8.5,
    "Steel Joker": 8.5,
    "Canio": 9.0,
    "Yorick": 8.5,
    "Chicot": 8.5,

    # ============================================================
    # A-Tier (7-8): Very strong, run-accelerating
    # ============================================================
    "Mime": 8.0,
    "Hack": 7.5,
    "Dusk": 7.5,
    "Constellation": 7.5,
    "Blackboard": 7.5,
    "The Duo": 7.0,
    "The Trio": 7.0,
    "The Family": 7.0,
    "The Order": 7.0,
    "The Tribe": 7.0,
    "Bull": 7.0,
    "Bootstraps": 7.0,
    "Vampire": 7.0,
    "Campfire": 7.5,
    "DNA": 7.5,
    "Invisible Joker": 7.0,
    "Lucky Cat": 7.0,
    "Joker Stencil": 7.5,
    "Glass Joker": 7.0,
    "Flower Pot": 7.0,
    "Driver's License": 7.0,
    "Seeing Double": 7.0,
    "Card Sharp": 7.0,
    "Throwback": 7.0,
    "Sock and Buskin": 7.5,
    "Hanging Chad": 7.0,
    "Seltzer": 7.0,

    # ============================================================
    # B-Tier (5-6): Solid role-players
    # ============================================================
    "Greedy Joker": 5.5,
    "Lusty Joker": 5.5,
    "Wrathful Joker": 5.5,
    "Gluttonous Joker": 5.5,
    "Scholar": 6.0,
    "Fibonacci": 6.0,
    "Scary Face": 5.0,
    "Even Steven": 5.5,
    "Odd Todd": 5.5,
    "Smiley Face": 5.0,
    "Walkie Talkie": 5.5,
    "Photograph": 6.5,
    "Hiker": 6.0,
    "Bloodstone": 6.5,
    "Arrowhead": 5.5,
    "Onyx Agate": 5.5,
    "Raised Fist": 5.0,
    "Stone Joker": 6.0,
    "Wee Joker": 6.5,
    "Runner": 5.5,
    "Square Joker": 5.5,
    "Spare Trousers": 5.5,
    "Castle": 5.5,
    "Flash Card": 5.0,
    "Supernova": 6.0,
    "Ride the Bus": 5.5,
    "Ceremonial Dagger": 5.0,
    "Green Joker": 5.0,
    "Loyalty Card": 6.0,
    "Space Joker": 6.0,
    "Rocket": 6.5,
    "Cloud 9": 6.0,
    "Golden Joker": 6.0,
    "To the Moon": 5.5,
    "Satellite": 6.0,
    "Rough Gem": 5.5,
    "Stuntman": 6.0,
    "Madness": 6.0,
    "Acrobat": 6.0,
    "Matador": 5.5,
    "Marble Joker": 5.5,
    "Shortcut": 6.0,
    "Smeared Joker": 6.0,
    "Four Fingers": 6.5,
    "Midas Mask": 5.5,
    "Pareidolia": 5.5,
    "Splash": 5.0,
    "Séance": 5.5,
    "Certificate": 5.5,
    "Ancient Joker": 6.0,
    "Shoot the Moon": 5.5,
    "Vagabond": 6.0,
    "Baseball Card": 6.5,
    "Cartomancer": 5.5,
    "Astronomer": 5.5,
    "Burnt Joker": 5.0,

    # ============================================================
    # C-Tier (3-4): Situational / early-game only
    # ============================================================
    "Joker": 3.0,
    "Jolly Joker": 3.5,
    "Zany Joker": 3.5,
    "Mad Joker": 3.5,
    "Crazy Joker": 3.0,
    "Droll Joker": 3.5,
    "Sly Joker": 3.0,
    "Wily Joker": 3.0,
    "Clever Joker": 3.0,
    "Devious Joker": 3.0,
    "Crafty Joker": 3.0,
    "Half Joker": 3.5,
    "Banner": 3.5,
    "Mystic Summit": 4.0,
    "Misprint": 3.0,
    "Abstract Joker": 3.5,
    "Blue Joker": 3.5,
    "Swashbuckler": 3.5,
    "Delayed Gratification": 4.0,
    "Business Card": 3.5,
    "Superposition": 4.0,
    "Red Card": 3.5,
    "Popcorn": 3.0,
    "Fortune Teller": 4.0,
    "Troubadour": 4.0,
    "Luchador": 4.0,
    "Mr. Bones": 4.5,
    "Merry Andy": 4.0,
    "Showman": 4.0,
    "Burglar": 4.0,
    "Erosion": 4.0,
    "Trading Card": 3.5,
    "Diet Cola": 3.5,
    "To Do List": 3.5,
    "Oops! All 6s": 4.0,
    "8 Ball": 4.0,
    "Sixth Sense": 3.5,
    "Ramen": 4.0,
    "Hit the Road": 4.5,

    # ============================================================
    # D-Tier (1-2): Generally weak
    # ============================================================
    "Ice Cream": 2.0,
    "Cavendish": 2.5,
    "Gros Michel": 2.5,
    "Turtle Bean": 2.5,
    "Riff-Raff": 2.0,
    "Drunkard": 2.5,
    "Juggler": 2.5,
    "Faceless Joker": 2.5,
    "Hallucination": 2.5,
    "Reserved Parking": 2.5,
    "Mail-In Rebate": 2.5,
    "Golden Ticket": 2.5,
    "Chaos the Clown": 2.0,
    "Credit Card": 2.5,
    "Egg": 2.0,
    "Gift Card": 2.5,
}


# ------------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------------


def get_joker_tier_score(name: str) -> float:
    """Return the tier score for a Joker by name.

    Defaults to 3.0 (C-tier) for unrecognised names.
    """
    return JOKER_TIER_SCORES.get(name, 3.0)


def is_multiplicative_joker(name: str) -> bool:
    """Return ``True`` if the Joker provides an xMult bonus."""
    return name in MULTIPLICATIVE_JOKERS
