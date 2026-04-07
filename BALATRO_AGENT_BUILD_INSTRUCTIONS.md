# BALATRO SUPERHUMAN AI AGENT — COMPLETE BUILD INSTRUCTIONS FOR CURSOR

## MASTER DIRECTIVE

You are building a superhuman Balatro AI agent from scratch. This document is the single source of truth for the entire project. Follow every instruction precisely, in order, phase by phase. Do not skip steps. Do not make assumptions about game mechanics — implement exactly what is specified. When in doubt, ask for clarification rather than guessing.

The project name is `balatro-agent`. The language is Python 3.11+. The project uses `uv` for dependency management. All code must be fully typed with type hints. All modules must include docstrings. All game logic must have unit tests.

---

## TABLE OF CONTENTS

1. Project Initialization and Repository Structure
2. Phase 1: Core Data Models and Type System
3. Phase 2: Game Engine — State Machine and Core Loop
4. Phase 3: Game Engine — Scoring Engine and Activation Sequence
5. Phase 4: Game Engine — Joker System
6. Phase 5: Game Engine — Consumables, Vouchers, and Tags
7. Phase 6: Game Engine — Shop, Economy, and Boss Blinds
8. Phase 7: Game Engine — Deck Implementations
9. Phase 8: Game Engine — Seed System and Deterministic RNG
10. Phase 9: Gymnasium Environment Wrapper
11. Phase 10: Computer Vision Pipeline
12. Phase 11: Knowledge Base and Heuristic Priors
13. Phase 12: Reinforcement Learning Agent Architecture
14. Phase 13: Evaluation and Interpretability Framework
15. Phase 14: Integration, CLI, and Deployment
16. Appendix A: Complete Joker Reference
17. Appendix B: Scoring Mathematics Reference
18. Appendix C: Testing Strategy

---

## 1. PROJECT INITIALIZATION AND REPOSITORY STRUCTURE

### 1.1 — Create the Repository

```bash
mkdir balatro-agent
cd balatro-agent
uv init
uv venv
source .venv/bin/activate
```

### 1.2 — Install Core Dependencies

```bash
uv add numpy torch gymnasium pydantic
uv add --dev pytest pytest-cov mypy ruff
```

Additional dependencies will be added per-phase as needed. Do not install everything upfront.

### 1.3 — Directory Structure

Create the following directory tree exactly. Every directory must contain an `__init__.py` file. Do not deviate from this structure.

```
balatro-agent/
├── pyproject.toml
├── README.md
├── BALATRO_AGENT_BUILD_INSTRUCTIONS.md    # This file
│
├── src/
│   └── balatro/
│       ├── __init__.py
│       │
│       ├── engine/                         # Headless game reimplementation
│       │   ├── __init__.py
│       │   ├── models.py                   # All data models, enums, dataclasses
│       │   ├── state.py                    # GameState container and state transitions
│       │   ├── deck.py                     # Deck construction and deck-specific rules
│       │   ├── hand_evaluator.py           # Poker hand identification
│       │   ├── scoring.py                  # Full scoring pipeline with activation sequence
│       │   ├── jokers.py                   # All 150 Joker implementations
│       │   ├── joker_registry.py           # Joker lookup, instantiation, tier data
│       │   ├── consumables.py              # Tarot, Planet, and Spectral card effects
│       │   ├── vouchers.py                 # Voucher definitions and effects
│       │   ├── tags.py                     # Tag definitions and effects
│       │   ├── boss_blinds.py              # Boss Blind modifier implementations
│       │   ├── shop.py                     # Shop generation, pricing, reroll logic
│       │   ├── economy.py                  # Money management, interest, payouts
│       │   ├── rng.py                      # Seeded pseudorandom number generator
│       │   ├── events.py                   # Event bus for entity communication
│       │   ├── game_loop.py                # Main game loop orchestration
│       │   └── constants.py                # All magic numbers, base values, tables
│       │
│       ├── env/                            # Gymnasium environment
│       │   ├── __init__.py
│       │   ├── balatro_env.py              # Main Gymnasium Env class
│       │   ├── observation.py              # Observation space encoding
│       │   ├── action_space.py             # Action space definition and masking
│       │   ├── reward.py                   # Reward shaping and potential functions
│       │   └── wrappers.py                 # Observation flattening, normalization
│       │
│       ├── vision/                         # Computer vision pipeline
│       │   ├── __init__.py
│       │   ├── capture.py                  # Screen capture (DDA / platform-specific)
│       │   ├── detector.py                 # YOLO-based entity detection
│       │   ├── ocr.py                      # OCR for numerical state extraction
│       │   ├── template_matcher.py         # Template matching for static UI elements
│       │   ├── state_parser.py             # Translates vision output → observation tensor
│       │   └── regions.py                  # Screen region definitions (ROIs)
│       │
│       ├── agent/                          # RL agent architecture
│       │   ├── __init__.py
│       │   ├── networks.py                 # Policy and value network architectures
│       │   ├── tactical_agent.py           # Blind-phase decision making
│       │   ├── strategic_agent.py          # Shop/meta-phase decision making
│       │   ├── ppo.py                      # PPO implementation
│       │   ├── trainer.py                  # Training loop orchestration
│       │   └── buffers.py                  # Rollout and experience buffers
│       │
│       ├── knowledge/                      # Heuristic priors and meta-knowledge
│       │   ├── __init__.py
│       │   ├── joker_tiers.py              # Joker tier rankings
│       │   ├── economy_rules.py            # Interest thresholds, economy benchmarks
│       │   ├── deck_profiles.py            # Deck-specific strategy profiles
│       │   ├── hand_scaling.py             # Hand-type scaling curves
│       │   └── meta_strategies.py          # High-level build archetypes
│       │
│       └── evaluation/                     # Evaluation and interpretability
│           ├── __init__.py
│           ├── benchmark.py                # Seeded benchmark runner
│           ├── metrics.py                  # Win rate, score differential tracking
│           ├── interpretability.py         # SHAP/LIME integration
│           └── visualizer.py               # Decision visualization and reporting
│
├── tests/
│   ├── __init__.py
│   ├── engine/
│   │   ├── __init__.py
│   │   ├── test_models.py
│   │   ├── test_hand_evaluator.py
│   │   ├── test_scoring.py
│   │   ├── test_jokers.py
│   │   ├── test_consumables.py
│   │   ├── test_boss_blinds.py
│   │   ├── test_shop.py
│   │   ├── test_economy.py
│   │   ├── test_rng.py
│   │   └── test_game_loop.py
│   ├── env/
│   │   ├── __init__.py
│   │   ├── test_observation.py
│   │   ├── test_action_space.py
│   │   └── test_reward.py
│   └── integration/
│       ├── __init__.py
│       └── test_full_run.py
│
├── data/
│   ├── joker_data.json                     # All 150 Joker definitions
│   ├── consumable_data.json                # Tarot/Planet/Spectral definitions
│   ├── boss_blind_data.json                # Boss Blind definitions
│   ├── voucher_data.json                   # Voucher definitions
│   ├── tag_data.json                       # Tag definitions
│   └── hand_base_values.json               # Base chips/mult for each hand type
│
├── models/                                 # Trained model checkpoints (gitignored)
│   └── .gitkeep
│
├── vision_data/                            # CV training data (gitignored)
│   ├── templates/                          # Template images for matching
│   └── yolo/                               # YOLO training datasets
│
└── scripts/
    ├── train.py                            # Main training entrypoint
    ├── evaluate.py                         # Evaluation entrypoint
    ├── play_live.py                        # Live game integration entrypoint
    └── collect_vision_data.py              # Screenshot collection for CV training
```

### 1.4 — pyproject.toml Configuration

```toml
[project]
name = "balatro-agent"
version = "0.1.0"
description = "Superhuman Balatro AI agent using hierarchical reinforcement learning"
requires-python = ">=3.11"
dependencies = [
    "numpy>=1.26",
    "torch>=2.1",
    "gymnasium>=0.29",
    "pydantic>=2.0",
]

[project.optional-dependencies]
vision = ["ultralytics>=8.0", "opencv-python>=4.8", "paddleocr>=2.7", "mss>=9.0"]
training = ["tensorboard>=2.15", "wandb>=0.16"]
interpretability = ["shap>=0.43", "lime>=0.2"]
dev = ["pytest>=7.4", "pytest-cov>=4.1", "mypy>=1.7", "ruff>=0.1"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-v --tb=short"

[tool.mypy]
python_version = "3.11"
strict = true
warn_return_any = true

[tool.ruff]
target-version = "py311"
line-length = 100
```

### 1.5 — Create All `__init__.py` Files and Skeleton Files

After creating the directory structure, create every file listed above as an empty skeleton with a module-level docstring describing its purpose. Example:

```python
"""Hand evaluation module for identifying poker hand types from played cards."""
```

Run `pytest` to confirm the project imports cleanly before proceeding.

---

## 2. PHASE 1: CORE DATA MODELS AND TYPE SYSTEM

**File: `src/balatro/engine/models.py`**

This file defines every data structure used across the entire engine. Every entity in Balatro — cards, Jokers, consumables, vouchers, blinds — must be represented as a typed, immutable or controlled-mutation data structure. Use Pydantic `BaseModel` for serialization-capable structures and Python `enum.Enum` / `enum.IntEnum` for categorical types.

### 2.1 — Enumerations

Define the following enumerations exactly. The integer values matter for the observation space encoding.

```python
from enum import Enum, IntEnum

class Suit(IntEnum):
    """Card suits. Integer values used for observation encoding."""
    SPADES = 0
    HEARTS = 1
    CLUBS = 2
    DIAMONDS = 3

class Rank(IntEnum):
    """Card ranks. Values are unique ordinals (2-14) for observation encoding.

    IMPORTANT: Python IntEnum requires unique member values, so Rank uses ordinal
    values (2-14) rather than chip values. Chip values (J/Q/K = 10, Ace = 11) are
    stored in RANK_CHIP_VALUES in constants.py. Use RANK_CHIP_VALUES[rank.value]
    to get the chip value for a rank.
    """
    TWO = 2
    THREE = 3
    FOUR = 4
    FIVE = 5
    SIX = 6
    SEVEN = 7
    EIGHT = 8
    NINE = 9
    TEN = 10
    JACK = 11
    QUEEN = 12
    KING = 13
    ACE = 14

class Enhancement(IntEnum):
    """Card enhancements applied via Tarot cards."""
    NONE = 0
    BONUS = 1       # +30 chips
    MULT = 2        # +4 mult
    WILD = 3        # counts as all suits
    GLASS = 4       # x2 mult, 1/4 chance to destroy
    STEEL = 5       # x1.5 mult while held in hand
    STONE = 6       # +50 chips, no rank or suit
    GOLD = 7        # $3 when held at end of round
    LUCKY = 8       # 1/5 chance +20 mult, 1/15 chance $20

class Edition(IntEnum):
    """Card or Joker editions affecting scoring."""
    NONE = 0
    FOIL = 1        # +50 chips
    HOLOGRAPHIC = 2 # +10 mult
    POLYCHROME = 3  # x1.5 mult
    NEGATIVE = 4    # +1 joker slot (Jokers only)

class Seal(IntEnum):
    """Card seals providing special effects."""
    NONE = 0
    GOLD = 1        # $3 when played and scored
    RED = 2         # retrigger card once
    BLUE = 3        # creates Planet card when held at end of round
    PURPLE = 4      # creates Tarot card when discarded

class HandType(IntEnum):
    """All poker hand types recognized by Balatro, ordered by base strength."""
    HIGH_CARD = 0
    PAIR = 1
    TWO_PAIR = 2
    THREE_OF_A_KIND = 3
    STRAIGHT = 4
    FLUSH = 5
    FULL_HOUSE = 6
    FOUR_OF_A_KIND = 7
    STRAIGHT_FLUSH = 8
    ROYAL_FLUSH = 9
    FIVE_OF_A_KIND = 10
    FLUSH_HOUSE = 11
    FLUSH_FIVE = 12

class GamePhase(Enum):
    """Discrete game phases controlling available actions."""
    BLIND_SELECT = "blind_select"       # choosing small/big/boss or skipping
    HAND = "hand"                       # playing or discarding during a blind
    SHOP = "shop"                       # purchasing between rounds
    PACK_OPEN = "pack_open"             # selecting from an opened booster pack
    GAME_OVER = "game_over"             # run ended (win or loss)

class BlindType(IntEnum):
    """Types of blinds within an ante."""
    SMALL = 0
    BIG = 1
    BOSS = 2

class DeckType(Enum):
    """All 15 base decks in Balatro."""
    RED = "red"
    BLUE = "blue"
    YELLOW = "yellow"
    GREEN = "green"
    BLACK = "black"
    MAGIC = "magic"
    NEBULA = "nebula"
    GHOST = "ghost"
    ABANDONED = "abandoned"
    CHECKERED = "checkered"
    ANAGLYPH = "anaglyph"
    PAINTED = "painted"
    PLASMA = "plasma"
    ERRATIC = "erratic"
    ZODIAC = "zodiac"

class Stake(IntEnum):
    """Difficulty tiers. This project focuses on WHITE only."""
    WHITE = 0
    RED = 1
    GREEN = 2
    BLACK = 3
    BLUE = 4
    PURPLE = 5
    ORANGE = 6
    GOLD = 7

class JokerRarity(IntEnum):
    """Joker rarity tiers affecting shop appearance probability."""
    COMMON = 0
    UNCOMMON = 1
    RARE = 2
    LEGENDARY = 3
```

### 2.2 — Card Model

```python
from pydantic import BaseModel, Field
from uuid import uuid4

class Card(BaseModel):
    """A single playing card with all modifications tracked."""
    id: str = Field(default_factory=lambda: str(uuid4()))
    rank: Rank
    suit: Suit
    enhancement: Enhancement = Enhancement.NONE
    edition: Edition = Edition.NONE
    seal: Seal = Seal.NONE
    base_chips: int = 0  # computed from rank on creation
    is_face_card: bool = False  # True for J, Q, K; modified by Pareidolia

    def model_post_init(self, __context) -> None:
        """Set base_chips from rank and determine face card status."""
        from balatro.engine.constants import RANK_CHIP_VALUES
        self.base_chips = RANK_CHIP_VALUES[self.rank.value]
        self.is_face_card = self.rank in (Rank.JACK, Rank.QUEEN, Rank.KING)
```

**RANK VALUE PATTERN:** The `Rank` enum uses unique ordinal values (2-14) for observation
encoding and enum correctness. Two separate mappings exist:

1. **`RANK_CHIP_VALUES`** (in `constants.py`): Maps `Rank.value → chip value` (J/Q/K → 10, Ace → 11, number cards → face value). Used by `Card.model_post_init` to set `base_chips`.
2. **`RANK_ORDER`** (in `models.py`): Maps `Rank → ordinal int` for hand evaluation (straights, ordering). Since ordinal values match the enum values, `RANK_ORDER[rank] == rank.value`.

```python
RANK_ORDER: dict[Rank, int] = {
    Rank.ACE: 14,  # Ace is high by default; also counts as 1 for A-2-3-4-5
    Rank.KING: 13,
    Rank.QUEEN: 12,
    Rank.JACK: 11,
    Rank.TEN: 10,
    Rank.NINE: 9,
    Rank.EIGHT: 8,
    Rank.SEVEN: 7,
    Rank.SIX: 6,
    Rank.FIVE: 5,
    Rank.FOUR: 4,
    Rank.THREE: 3,
    Rank.TWO: 2,
}
```

### 2.3 — Joker Model

```python
class JokerCard(BaseModel):
    """A Joker occupying a slot in the Joker rack."""
    id: str = Field(default_factory=lambda: str(uuid4()))
    joker_id: int              # unique identifier from joker_data.json (0-149)
    name: str
    description: str
    rarity: JokerRarity
    edition: Edition = Edition.NONE
    cost: int                  # base shop price
    sell_value: int = 0        # computed as floor(cost / 2) + edition bonus

    # Mutable state for scaling Jokers
    internal_value: float = 0.0  # used by scaling jokers (e.g., Ice Cream, Runner)

    # Activation metadata
    activation_phase: str = "independent"  # "on_scored", "on_held", "independent", "on_played", "on_discard"
```

### 2.4 — Consumable Models

```python
class TarotCard(BaseModel):
    """A Tarot consumable card."""
    id: str = Field(default_factory=lambda: str(uuid4()))
    tarot_id: int
    name: str
    description: str
    cost: int = 3

class PlanetCard(BaseModel):
    """A Planet consumable card that upgrades a hand type."""
    id: str = Field(default_factory=lambda: str(uuid4()))
    planet_id: int
    name: str
    target_hand: HandType
    chips_add: int
    mult_add: int
    cost: int = 3

class SpectralCard(BaseModel):
    """A Spectral consumable card with powerful effects."""
    id: str = Field(default_factory=lambda: str(uuid4()))
    spectral_id: int
    name: str
    description: str
    cost: int = 4
```

### 2.5 — Voucher Model

```python
class Voucher(BaseModel):
    """A Voucher providing a permanent run-wide upgrade."""
    voucher_id: int
    name: str
    description: str
    cost: int = 10
    tier: int = 1  # 1 = base, 2 = upgraded version
    is_purchased: bool = False
```

### 2.6 — Blind Model

```python
class Blind(BaseModel):
    """A blind the player must defeat or skip."""
    blind_type: BlindType
    base_chips_required: int
    reward_money: int
    boss_blind_id: int | None = None  # only for BOSS type
    boss_effect_name: str | None = None
    is_defeated: bool = False
    is_skipped: bool = False
```

### 2.7 — Hand Level Tracking

```python
class HandLevel(BaseModel):
    """Tracks the level (Planet card upgrades) of a specific hand type."""
    hand_type: HandType
    level: int = 1
    base_chips: int      # base value at level 1
    base_mult: int       # base value at level 1
    chips_per_level: int  # added per Planet card use
    mult_per_level: int   # added per Planet card use

    @property
    def current_chips(self) -> int:
        return self.base_chips + (self.level - 1) * self.chips_per_level

    @property
    def current_mult(self) -> int:
        return self.base_mult + (self.level - 1) * self.mult_per_level
```

### 2.8 — Master Game State

```python
class GameState(BaseModel):
    """Complete observable state of a Balatro run."""

    # Run configuration
    deck_type: DeckType
    stake: Stake = Stake.WHITE
    seed: int = 0

    # Progression
    current_ante: int = 1          # 1-8 (8 = final)
    current_blind: BlindType = BlindType.SMALL
    game_phase: GamePhase = GamePhase.BLIND_SELECT
    is_endless: bool = False

    # Cards
    full_deck: list[Card] = []     # all cards in the run's deck
    draw_pile: list[Card] = []     # cards available to draw
    hand: list[Card] = []          # current hand (up to 8 cards, or modified)
    discard_pile: list[Card] = []  # discarded cards
    played_cards: list[Card] = []  # cards currently played this hand

    # Jokers
    jokers: list[JokerCard] = []   # active jokers (ordered, left to right)
    max_joker_slots: int = 5       # modified by Black Deck, Negative edition

    # Consumables
    consumables: list[TarotCard | PlanetCard | SpectralCard] = []
    max_consumable_slots: int = 2  # modified by Crystal Ball voucher

    # Economy
    money: int = 4                 # starting money
    interest_cap: int = 5          # max interest per round ($1 per $5 held)
    interest_rate: float = 1.0     # dollars per $5 held

    # Round state
    hands_remaining: int = 4       # plays left this blind
    discards_remaining: int = 3    # discards left this blind
    hand_size: int = 8             # cards dealt to hand
    current_score: int = 0         # chips scored this blind so far
    blind_target: int = 0          # chips needed to defeat current blind

    # Hand levels
    hand_levels: dict[HandType, HandLevel] = {}

    # Vouchers
    active_vouchers: list[Voucher] = []

    # Tags
    pending_tags: list = []        # tags earned from skipping blinds

    # Boss blind
    active_boss_effect: str | None = None

    # Shop state
    shop_slots: list = []          # current shop offerings
    shop_reroll_cost: int = 5      # cost to reroll shop
    free_rerolls: int = 0

    # Run statistics
    round_number: int = 0
    total_rounds_played: int = 0
```

### 2.9 — Constants File

**File: `src/balatro/engine/constants.py`**

```python
"""All base game constants, scoring tables, and magic numbers."""

# Base chips and multiplier for each hand type at level 1
HAND_BASE_VALUES: dict[str, tuple[int, int, int, int]] = {
    # (base_chips, base_mult, chips_per_level, mult_per_level)
    "HIGH_CARD":       (5,   1,  10,  1),
    "PAIR":            (10,  2,  15,  1),
    "TWO_PAIR":        (20,  2,  20,  1),
    "THREE_OF_A_KIND": (30,  3,  20,  2),
    "STRAIGHT":        (30,  4,  30,  3),
    "FLUSH":           (35,  4,  15,  2),
    "FULL_HOUSE":      (40,  4,  25,  3),
    "FOUR_OF_A_KIND":  (60,  7,  30,  3),
    "STRAIGHT_FLUSH":  (100, 8,  40,  4),
    "ROYAL_FLUSH":     (100, 8,  40,  4),
    "FIVE_OF_A_KIND":  (120, 12, 35,  3),
    "FLUSH_HOUSE":     (140, 14, 40,  4),
    "FLUSH_FIVE":      (160, 16, 40,  4),
}

# Ante base blind requirements (ante 1-8)
ANTE_BASE_SCORES: list[int] = [
    300,    # Ante 1
    800,    # Ante 2
    2800,   # Ante 3
    6000,   # Ante 4
    11000,  # Ante 5
    20000,  # Ante 6
    35000,  # Ante 7
    50000,  # Ante 8
]

# Blind multipliers applied to ante base score
BLIND_SCORE_MULTIPLIERS: dict[str, float] = {
    "SMALL": 1.0,
    "BIG": 1.5,
    # BOSS varies: 1.0, 2.0, or 4.0 depending on boss effect
}

# Money rewards for defeating blinds
BLIND_REWARDS: dict[str, int] = {
    "SMALL": 3,
    "BIG": 4,
    # BOSS reward = 5
}

# Shop constants
BASE_SHOP_SLOTS: int = 2
REROLL_BASE_COST: int = 5
BOOSTER_PACK_SLOTS: int = 2

# Economy constants
BASE_INTEREST_CAP: int = 5        # $1 per $5 held, max $5
SEED_MONEY_CAP: int = 10          # with Seed Money voucher
MONEY_TREE_CAP: int = 20          # with Money Tree voucher
INTEREST_THRESHOLD: int = 5       # $5 increments

# Starting values
STARTING_MONEY: int = 4
STARTING_HANDS: int = 4
STARTING_DISCARDS: int = 3
STARTING_HAND_SIZE: int = 8
STARTING_JOKER_SLOTS: int = 5
STARTING_CONSUMABLE_SLOTS: int = 2

# Card enhancement values
ENHANCEMENT_VALUES: dict[str, dict] = {
    "BONUS":  {"chips": 30},
    "MULT":   {"mult": 4},
    "WILD":   {},  # counts as all suits
    "GLASS":  {"x_mult": 2.0, "destroy_chance": 0.25},
    "STEEL":  {"x_mult": 1.5},  # when held in hand
    "STONE":  {"chips": 50},     # no rank/suit
    "GOLD":   {"money": 3},      # end of round when held
    "LUCKY":  {"mult_chance": 0.2, "mult_bonus": 20, "money_chance": 1/15, "money_bonus": 20},
}

# Edition values
EDITION_VALUES: dict[str, dict] = {
    "FOIL":        {"chips": 50},
    "HOLOGRAPHIC": {"mult": 10},
    "POLYCHROME":  {"x_mult": 1.5},
    "NEGATIVE":    {"joker_slots": 1},  # Jokers only
}

# Joker rarity weights for shop generation
JOKER_RARITY_WEIGHTS: dict[str, float] = {
    "COMMON":    0.70,
    "UNCOMMON":  0.25,
    "RARE":      0.05,
    "LEGENDARY": 0.003,
}

# Maximum cards that can be played/selected
MAX_CARDS_PLAYED: int = 5
MIN_WORD_LENGTH: int = 1  # minimum cards in a valid play

# Chip values for each rank (keyed by Rank ordinal value)
# J/Q/K = 10 chips, Ace = 11 chips, number cards = face value
RANK_CHIP_VALUES: dict[int, int] = {
    2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9,
    10: 10,   # Ten
    11: 10,   # Jack
    12: 10,   # Queen
    13: 10,   # King
    14: 11,   # Ace
}
```

### 2.10 — Write Tests

**File: `tests/engine/test_models.py`**

Write tests confirming:
- All enums have the correct integer values
- Card creation sets `base_chips` correctly from rank
- `is_face_card` is True for J, Q, K and False otherwise
- HandLevel computes `current_chips` and `current_mult` correctly at levels 1, 2, 5, 10
- GameState initializes with correct defaults

Run `pytest tests/engine/test_models.py` and confirm all pass before proceeding.

---

## 3. PHASE 2: GAME ENGINE — STATE MACHINE AND CORE LOOP

**File: `src/balatro/engine/events.py`**

### 3.1 — Event Bus System

The Balatro engine requires an event-driven architecture because Jokers, enhancements, vouchers, and boss blinds all intercept and modify the normal execution flow. Implement a synchronous event bus.

```python
"""Event bus for decoupled entity communication."""
from enum import Enum
from typing import Any, Callable
from collections import defaultdict

class EventType(Enum):
    """All events broadcast during game execution."""
    # Scoring events
    HAND_PLAYED = "hand_played"              # fired when a hand is submitted
    CARD_SCORED = "card_scored"              # fired per-card during scoring
    CARD_HELD_SCORED = "card_held_scored"    # fired per-card held in hand
    HAND_SCORED = "hand_scored"              # fired after full hand resolution
    SCORING_COMPLETE = "scoring_complete"    # fired after all scoring phases

    # Card events
    CARD_DISCARDED = "card_discarded"        # fired per-card on discard
    CARD_DESTROYED = "card_destroyed"        # glass cards, etc.
    CARD_ADDED = "card_added"               # card added to deck
    CARD_REMOVED = "card_removed"           # card removed from deck

    # Round events
    BLIND_SELECTED = "blind_selected"        # blind chosen (play or skip)
    BLIND_DEFEATED = "blind_defeated"        # blind cleared
    BLIND_FAILED = "blind_failed"           # ran out of hands
    BLIND_SKIPPED = "blind_skipped"         # skipped for tag

    # Shop events
    SHOP_ENTERED = "shop_entered"
    ITEM_PURCHASED = "item_purchased"
    SHOP_REROLLED = "shop_rerolled"
    SHOP_EXITED = "shop_exited"

    # Economy events
    MONEY_GAINED = "money_gained"
    MONEY_SPENT = "money_spent"
    INTEREST_CALCULATED = "interest_calculated"

    # Joker events
    JOKER_ADDED = "joker_added"
    JOKER_REMOVED = "joker_removed"
    JOKER_SOLD = "joker_sold"
    JOKER_TRIGGERED = "joker_triggered"

    # Consumable events
    CONSUMABLE_USED = "consumable_used"
    PLANET_USED = "planet_used"
    TAROT_USED = "tarot_used"
    SPECTRAL_USED = "spectral_used"

    # Game state events
    ANTE_ADVANCED = "ante_advanced"
    GAME_WON = "game_won"
    GAME_LOST = "game_lost"

    # Round timing
    ROUND_START = "round_start"
    ROUND_END = "round_end"
    END_OF_ROUND_MONEY = "end_of_round_money"


class EventBus:
    """Synchronous event bus. Listeners execute in registration order."""

    def __init__(self):
        self._listeners: dict[EventType, list[Callable]] = defaultdict(list)

    def subscribe(self, event_type: EventType, callback: Callable) -> None:
        """Register a callback for an event type."""
        self._listeners[event_type].append(callback)

    def unsubscribe(self, event_type: EventType, callback: Callable) -> None:
        """Remove a callback."""
        if callback in self._listeners[event_type]:
            self._listeners[event_type].remove(callback)

    def emit(self, event_type: EventType, **kwargs: Any) -> list[Any]:
        """Fire an event and collect all listener return values."""
        results = []
        for callback in self._listeners[event_type]:
            result = callback(**kwargs)
            if result is not None:
                results.append(result)
        return results

    def clear(self) -> None:
        """Remove all listeners."""
        self._listeners.clear()
```

### 3.2 — State Transitions

**File: `src/balatro/engine/state.py`**

Implement the following state transition methods on a `GameStateManager` class that wraps `GameState`:

```
BLIND_SELECT → (play) → HAND
BLIND_SELECT → (skip) → BLIND_SELECT (next blind) or SHOP
HAND → (play cards) → HAND (if blind not yet met)
HAND → (play cards) → BLIND_SELECT (if blind met, move to next blind or shop)
HAND → (discard) → HAND
HAND → (no hands left, score < target) → GAME_OVER
SHOP → (purchase/reroll/skip) → SHOP
SHOP → (exit) → BLIND_SELECT
```

The `GameStateManager` must:
1. Validate every action against the current phase before executing
2. Return an `ActionResult` dataclass indicating success/failure and any state changes
3. Never allow illegal state transitions
4. Maintain a full action history for replay and debugging

```python
class GameStateManager:
    """Manages game state transitions and validates all actions."""

    def __init__(self, state: GameState, event_bus: EventBus):
        self.state = state
        self.events = event_bus
        self.action_history: list[dict] = []

    def select_blind(self, action: str) -> ActionResult:
        """Handle blind selection: 'play' or 'skip'."""
        assert self.state.game_phase == GamePhase.BLIND_SELECT
        # Implementation: validate, update state, emit events, return result

    def play_hand(self, card_indices: list[int]) -> ActionResult:
        """Play selected cards as a poker hand."""
        assert self.state.game_phase == GamePhase.HAND
        assert 1 <= len(card_indices) <= MAX_CARDS_PLAYED
        # Implementation: identify hand, run scoring pipeline, check blind target

    def discard_cards(self, card_indices: list[int]) -> ActionResult:
        """Discard selected cards and draw replacements."""
        assert self.state.game_phase == GamePhase.HAND
        assert self.state.discards_remaining > 0
        assert 1 <= len(card_indices) <= MAX_CARDS_PLAYED
        # Implementation: remove cards, draw replacements, emit events

    def shop_action(self, action_type: str, target_index: int = 0) -> ActionResult:
        """Handle shop actions: buy, sell, reroll, use_consumable, rearrange_jokers, exit."""
        assert self.state.game_phase == GamePhase.SHOP
        # Implementation varies by action_type

    def pack_select(self, card_index: int) -> ActionResult:
        """Select a card from an opened booster pack."""
        assert self.state.game_phase == GamePhase.PACK_OPEN
        # Implementation: apply selection, close pack
```

### 3.3 — Game Loop Orchestration

**File: `src/balatro/engine/game_loop.py`**

Implement the high-level game loop that initializes a run and steps through it:

```python
class GameLoop:
    """Orchestrates a complete Balatro run from start to finish."""

    def __init__(self, deck_type: DeckType, seed: int, stake: Stake = Stake.WHITE):
        self.state_manager: GameStateManager
        self.event_bus: EventBus
        # Initialize: create deck, set starting conditions, apply deck-specific rules

    def initialize_run(self) -> GameState:
        """Set up a new run: build deck, shuffle, set ante 1, deal initial hand."""

    def step(self, action: dict) -> tuple[GameState, float, bool, dict]:
        """Execute one action and return (state, reward, done, info).
        This is the interface the Gymnasium env will call."""

    def get_legal_actions(self) -> list[dict]:
        """Return all legal actions for the current game phase."""

    def _advance_ante(self) -> None:
        """Move to next ante after defeating boss blind."""

    def _deal_hand(self) -> None:
        """Draw cards from draw pile to fill hand to hand_size."""

    def _setup_blind(self, blind_type: BlindType) -> None:
        """Configure a blind: set target score, apply boss effects."""

    def _end_round(self) -> None:
        """Process end-of-round: calculate money, interest, reset draw pile."""

    def _generate_shop(self) -> None:
        """Generate shop offerings using seeded RNG."""
```

### 3.4 — Write Tests

Test the state machine transitions:
- Confirm illegal transitions raise assertions
- Confirm a minimal run flows through BLIND_SELECT → HAND → SHOP → BLIND_SELECT correctly
- Confirm game_over triggers when hands_remaining hits 0 with score below target
- Confirm ante advances correctly after boss blind defeat

---

## 4. PHASE 3: GAME ENGINE — SCORING ENGINE AND ACTIVATION SEQUENCE

**This is the most critical and complex module in the entire project. Get this wrong and the agent learns incorrect game mechanics. Every single scoring interaction must match the original game exactly.**

**File: `src/balatro/engine/hand_evaluator.py`**

### 4.1 — Hand Type Identification

Implement a function that takes a list of 1-5 played `Card` objects and returns the identified `HandType`. The evaluator must:

1. Handle all 13 hand types (HIGH_CARD through FLUSH_FIVE)
2. Account for Wild cards (count as all suits for flush detection)
3. Account for Stone cards (no rank or suit — cannot contribute to pairs, straights, or flushes, but still score chips)
4. Handle the Shortcut Joker (straights can have gaps of 1)
5. Handle the Four Fingers Joker (flushes and straights need only 4 cards)
6. Handle the Smeared Joker (Hearts/Diamonds count as same suit; Spades/Clubs count as same suit)
7. Handle Splash Joker (every played card counts as scored, even non-contributing cards)

**CRITICAL: The hand evaluator must determine BOTH the hand type AND which specific cards "score" (i.e., contribute to the identified hand). Non-scoring cards in the played set do NOT trigger on-scored Joker effects unless Splash is active.**

```python
@dataclass
class HandEvaluation:
    """Result of evaluating a played hand."""
    hand_type: HandType
    scoring_cards: list[Card]       # cards that contribute to the hand
    non_scoring_cards: list[Card]   # cards played but not part of the hand
    all_played_cards: list[Card]    # full list in play order (left to right)
```

Implementation rules for hand detection (check in this priority order — highest hand type wins):
1. **FLUSH_FIVE**: 5 cards, all same rank, all same suit
2. **FLUSH_HOUSE**: 5 cards forming a full house, all same suit
3. **FIVE_OF_A_KIND**: 5 cards, all same rank
4. **ROYAL_FLUSH**: straight flush with 10-J-Q-K-A
5. **STRAIGHT_FLUSH**: 5 cards in sequence, all same suit
6. **FOUR_OF_A_KIND**: 4 cards same rank (can play 4 or 5 cards)
7. **FULL_HOUSE**: 3 of one rank + 2 of another
8. **FLUSH**: 5 cards same suit (4 with Four Fingers)
9. **STRAIGHT**: 5 cards in sequence (4 with Four Fingers; gaps of 1 allowed with Shortcut)
10. **THREE_OF_A_KIND**: 3 cards same rank
11. **TWO_PAIR**: 2 different pairs
12. **PAIR**: 2 cards same rank
13. **HIGH_CARD**: anything else

**Ace wrapping for straights:** Ace can be high (10-J-Q-K-A) or low (A-2-3-4-5) but NOT wrapping (Q-K-A-2-3 is NOT a straight).

### 4.2 — Scoring Pipeline

**File: `src/balatro/engine/scoring.py`**

This is the full activation sequence. Implement it as a class `ScoringEngine` with a single public method `score_hand()` that returns the final chip total.

**The scoring pipeline executes in this EXACT order. Do not reorder any steps.**

```python
class ScoringEngine:
    """Implements the complete Balatro scoring activation sequence."""

    def __init__(self, state: GameState, event_bus: EventBus):
        self.state = state
        self.events = event_bus

    def score_hand(self, evaluation: HandEvaluation) -> ScoringResult:
        """Execute the full scoring pipeline and return the result."""

        # Initialize accumulators
        chips: float = 0.0
        mult: float = 0.0

        # ─── STAGE 0: Boss Blind Effects ───
        # Apply boss blind modifications (e.g., The Flint halves base chips/mult)
        hand_level = self.state.hand_levels[evaluation.hand_type]
        base_chips = hand_level.current_chips
        base_mult = hand_level.current_mult
        base_chips, base_mult = self._apply_boss_blind_to_base(base_chips, base_mult)

        chips += base_chips
        mult += base_mult

        # ─── STAGE 1: "On Played" Jokers ───
        # Jokers that trigger when a hand is played, BEFORE any card scoring.
        # Process left to right.
        # Examples: Green Joker (scaling), DNA, To Do List
        for joker in self.state.jokers:
            chips, mult = self._apply_joker_on_played(joker, evaluation, chips, mult)

        # ─── STAGE 2: Played Cards Scoring (left to right) ───
        # Each SCORING card activates in sequence.
        scoring_cards = evaluation.scoring_cards
        if self._has_splash_joker():
            scoring_cards = evaluation.all_played_cards

        for card in scoring_cards:
            # Step 2a: Base chip value
            card_chips = card.base_chips
            if card.enhancement == Enhancement.STONE:
                card_chips = 50  # Stone overrides base chips
            if card.enhancement == Enhancement.BONUS:
                card_chips += 30  # Bonus adds flat chips

            chips += card_chips

            # Step 2b: Card enhancement effects (mult)
            if card.enhancement == Enhancement.MULT:
                mult += 4
            if card.enhancement == Enhancement.GLASS:
                mult *= 2.0
            if card.enhancement == Enhancement.LUCKY:
                if self._rng_check(0.2):  # 1 in 5 chance
                    mult += 20

            # Step 2c: Card edition effects
            if card.edition == Edition.FOIL:
                chips += 50
            if card.edition == Edition.HOLOGRAPHIC:
                mult += 10
            if card.edition == Edition.POLYCHROME:
                mult *= 1.5

            # Step 2d: Card seal effects (Gold Seal = $3, handled in economy, not scoring)

            # Step 2e: "On Scored" Jokers (left to right)
            # Jokers that trigger per scoring card
            for joker in self.state.jokers:
                chips, mult = self._apply_joker_on_scored(joker, card, chips, mult)

            # Step 2f: Retriggers
            # Red Seal: repeat steps 2a-2e once
            # Mime Joker (on held cards): repeat for each Mime
            # Dusk (last hand of round): retrigger all
            retrigger_count = self._count_retriggers_for_card(card, is_played=True)
            for _ in range(retrigger_count):
                # Repeat the ENTIRE card scoring sequence (2a through 2e)
                chips, mult = self._retrigger_card_scoring(card, chips, mult)

        # ─── STAGE 3: Held-in-Hand Scoring (left to right) ───
        # Cards remaining in hand that have relevant effects
        for card in self.state.hand:
            if card not in evaluation.all_played_cards:
                # Steel enhancement
                if card.enhancement == Enhancement.STEEL:
                    mult *= 1.5

                # "On Held" Jokers (left to right)
                for joker in self.state.jokers:
                    chips, mult = self._apply_joker_on_held(joker, card, chips, mult)

                # Retriggers for held cards (Red Seal, Mime)
                retrigger_count = self._count_retriggers_for_card(card, is_played=False)
                for _ in range(retrigger_count):
                    chips, mult = self._retrigger_held_scoring(card, chips, mult)

        # ─── STAGE 4: Independent Joker Scoring (left to right) ───
        # Jokers that score after all cards are processed
        for joker in self.state.jokers:
            # Step 4a: Joker edition (Foil/Holo first, then base effect, then Poly)
            if joker.edition == Edition.FOIL:
                chips += 50

            # Step 4b: Base independent effect
            chips, mult = self._apply_joker_independent(joker, evaluation, chips, mult)

            # Step 4c: Joker-dependent-on-other-Jokers (Baseball Card)
            chips, mult = self._apply_joker_dependent(joker, chips, mult)

            if joker.edition == Edition.HOLOGRAPHIC:
                mult += 10
            if joker.edition == Edition.POLYCHROME:
                mult *= 1.5

        # ─── STAGE 5: Consumable Scoring ───
        # Observatory voucher: planet cards give x1.5 mult per matching planet held
        chips, mult = self._apply_observatory(evaluation, chips, mult)

        # ─── STAGE 6: Plasma Deck Special Rule ───
        # If Plasma deck: average chips and mult, then multiply
        if self.state.deck_type == DeckType.PLASMA:
            average = (chips + mult) / 2
            chips = average
            mult = average

        # ─── FINAL: Compute total score ───
        total_score = max(0, int(chips * mult))

        return ScoringResult(
            hand_type=evaluation.hand_type,
            chips=chips,
            mult=mult,
            total_score=total_score,
            # ... additional debug info
        )
```

### 4.3 — Retrigger Mathematics

Implement retrigger counting as a separate method. The retrigger count for a card is the SUM of:
- 1 if the card has a Red Seal
- 1 per active Mime Joker (held cards only)
- 1 if Dusk Joker is active AND this is the last hand of the round
- 1 if Hack Joker is active AND the card is rank 2, 3, 4, or 5
- 1 per Seltzer Joker active (retrigger all played cards)
- Hanging Chad: retrigger the FIRST played card once

Each retrigger repeats the FULL scoring sequence for that card (base chips → enhancement → edition → on-scored Jokers). This means multiplicative effects compound exponentially with retrigger count.

### 4.4 — Write Comprehensive Scoring Tests

**File: `tests/engine/test_scoring.py`**

Create test cases for:
1. A basic High Card with no modifiers → verify chips = rank + base_chips, mult = base_mult
2. A Pair of 10s → verify base chips = 10+10 + hand_base, mult = hand_base_mult
3. A Flush with one Foil card → verify +50 chips on that card
4. A hand with one Polychrome card on the rightmost position → verify x1.5 at the end
5. A hand with one Polychrome card on the leftmost position → verify x1.5 applied early (lower total)
6. A held Steel card → verify x1.5 mult
7. A Red Seal card → verify double scoring
8. A Glass card → verify x2 mult
9. Mult Joker (+4) to the LEFT of a Polychrome Joker (x1.5) → verify correct ordering
10. The reverse ordering of test 9 → verify lower score
11. Plasma Deck scoring → verify averaging behavior

**Every test must include the expected final score computed by hand.**

---

## 5. PHASE 4: GAME ENGINE — JOKER SYSTEM

**File: `src/balatro/engine/jokers.py`**

### 5.1 — Joker Architecture

Each of the 150 Jokers must be implemented as a handler function or class that registers with the event bus at the appropriate activation phase. Use a registry pattern:

```python
class JokerHandler:
    """Base class for all Joker effect handlers."""

    def __init__(self, joker_card: JokerCard, state: GameState, event_bus: EventBus):
        self.joker = joker_card
        self.state = state
        self.events = event_bus

    def on_played(self, evaluation: HandEvaluation, chips: float, mult: float) -> tuple[float, float]:
        """Called in Stage 1: before card scoring."""
        return chips, mult

    def on_scored(self, card: Card, evaluation: HandEvaluation, chips: float, mult: float) -> tuple[float, float]:
        """Called in Stage 2e: per scoring card."""
        return chips, mult

    def on_held(self, card: Card, evaluation: HandEvaluation, chips: float, mult: float) -> tuple[float, float]:
        """Called in Stage 3: per held card."""
        return chips, mult

    def independent(self, evaluation: HandEvaluation, chips: float, mult: float) -> tuple[float, float]:
        """Called in Stage 4: after all cards scored."""
        return chips, mult

    def on_discard(self, cards: list[Card]) -> None:
        """Called when cards are discarded."""
        pass

    def on_round_end(self) -> None:
        """Called at end of round."""
        pass

    def on_blind_select(self) -> None:
        """Called during blind selection."""
        pass

    def on_shop_enter(self) -> None:
        """Called when entering shop."""
        pass
```

### 5.2 — Joker Registry

**File: `src/balatro/engine/joker_registry.py`**

```python
JOKER_HANDLERS: dict[str, type[JokerHandler]] = {}

def register_joker(name: str):
    """Decorator to register a JokerHandler class."""
    def wrapper(cls):
        JOKER_HANDLERS[name] = cls
        return cls
    return wrapper

def create_joker_handler(joker_card: JokerCard, state: GameState, event_bus: EventBus) -> JokerHandler:
    """Instantiate the correct handler for a Joker card."""
    handler_cls = JOKER_HANDLERS.get(joker_card.name)
    if handler_cls is None:
        return JokerHandler(joker_card, state, event_bus)  # no-op default
    return handler_cls(joker_card, state, event_bus)
```

### 5.3 — Implement All 150 Jokers

Each Joker must be implemented as a registered handler class. Here are the implementation categories with representative examples. **Implement ALL 150 — do not skip any.**

**CATEGORY 1: Flat Chip Jokers (add chips to the total)**

```python
@register_joker("Joker")
class BaseJoker(JokerHandler):
    """The base Joker: +4 Mult"""
    def independent(self, evaluation, chips, mult):
        return chips, mult + 4
```

Other examples in this category:
- Jolly Joker: +8 Mult if hand contains a Pair
- Zany Joker: +12 Mult if hand contains Three of a Kind
- Mad Joker: +10 Mult if hand contains Two Pair
- Crazy Joker: +12 Mult if hand contains Straight
- Droll Joker: +10 Mult if hand contains Flush
- Sly Joker: +50 Chips if hand contains a Pair
- Wily Joker: +100 Chips if hand contains Three of a Kind
- Clever Joker: +80 Chips if hand contains Two Pair
- Devious Joker: +100 Chips if hand contains Straight
- Crafty Joker: +80 Chips if hand contains Flush

**CATEGORY 2: Scaling Jokers (accumulate value over time)**

```python
@register_joker("Ice Cream")
class IceCreamJoker(JokerHandler):
    """Starts at +100 Chips, loses 5 per hand played."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.joker.internal_value == 0:
            self.joker.internal_value = 100.0

    def independent(self, evaluation, chips, mult):
        return chips + self.joker.internal_value, mult

    def on_played(self, evaluation, chips, mult):
        self.joker.internal_value = max(0, self.joker.internal_value - 5)
        return chips, mult
```

Other scaling Jokers requiring `internal_value` tracking:
- Runner: +15 Chips if hand contains a Straight (cumulative)
- Wee Joker: +8 Chips each time a scored card is a 2
- Green Joker: +1 Mult per hand played, -1 per discard
- Red Card: +3 Mult per skip of a blind (cumulative)
- Obelisk: x1 Mult, +0.2 per consecutive hand of most played type
- Ride the Bus: +1 Mult per consecutive hand without a face card
- Constellation: x1.0 Mult, +0.1 per Planet card used
- Vampire: gains x Mult equal to consumed card enhancements
- Hologram: x1.0 Mult, +0.25 per card added to deck
- Loyalty Card: x4 Mult every 6 hands played
- Flash Card: +2 Mult per shop reroll

**CATEGORY 3: Multiplicative Jokers (multiply the current mult)**

```python
@register_joker("Blackboard")
class BlackboardJoker(JokerHandler):
    """x3 Mult if all cards held in hand are Spades or Clubs."""
    def independent(self, evaluation, chips, mult):
        held_cards = [c for c in self.state.hand if c not in evaluation.all_played_cards]
        if all(c.suit in (Suit.SPADES, Suit.CLUBS) for c in held_cards) and held_cards:
            return chips, mult * 3
        return chips, mult
```

Other multiplicative Jokers:
- The Duo: x2 Mult if hand contains a Pair
- The Trio: x3 Mult if hand contains Three of a Kind
- The Family: x4 Mult if hand contains Four of a Kind
- The Order: x3 Mult if hand contains a Straight
- The Tribe: x2 Mult if hand contains a Flush
- Stuntman: +250 Chips, -2 hand size
- Steel Joker: x1 Mult + 0.2 per Steel card in full deck
- Stone Joker: +25 Chips per Stone card in full deck
- Glass Joker: x1 Mult + 0.75 per Glass card in full deck

**CATEGORY 4: Per-Card Jokers (activate on specific scored or held cards)**

```python
@register_joker("Greedy Joker")
class GreedyJoker(JokerHandler):
    """Scored Diamond cards give +3 Mult."""
    def on_scored(self, card, evaluation, chips, mult):
        if card.suit == Suit.DIAMONDS or card.enhancement == Enhancement.WILD:
            return chips, mult + 3
        return chips, mult
```

Other per-card Jokers:
- Lusty Joker: +3 Mult per scored Heart
- Wrathful Joker: +3 Mult per scored Spade
- Gluttonous Joker: +3 Mult per scored Club
- Fibonacci: +8 Mult if scored card is Ace, 2, 3, 5, or 8
- Scary Face: +30 Chips if scored card is a face card
- Scholar: +20 Chips and +4 Mult if scored card is an Ace
- Even Steven: +4 Mult if scored card has even rank
- Odd Todd: +31 Chips if scored card has odd rank
- Smiley Face: +5 Mult if scored card is a face card
- Photograph: x2 Mult on first face card scored
- Baron: x1.5 Mult per King held in hand (on_held, not on_scored)
- Raised Fist: adds double the rank of lowest held card as Mult

**CATEGORY 5: Economy Jokers (generate or modify money)**

- Delayed Gratification: $2 per discard remaining at end of round
- Business Card: played face cards have 1/2 chance to give $2
- Rocket: +$1 money earned per Boss Blind defeated (cumulative)
- Golden Joker: +$4 at end of round
- Satellite: +$1 per Planet card used (cumulative)
- To the Moon: +$1 interest per $5 held
- Bull: +2 Chips per dollar held
- Bootstraps: +2 Mult per $5 held

**CATEGORY 6: Meta Jokers (modify game rules)**

- Pareidolia: All cards count as face cards
- Splash: Every played card scores
- Four Fingers: Flushes and Straights need only 4 cards
- Shortcut: Straights can have gaps of 1
- Smeared Joker: Hearts = Diamonds; Spades = Clubs for suit matching
- Midas Mask: All face cards become Gold cards when played
- Blueprint: Copies the ability of the Joker to its right
- Brainstorm: Copies the ability of the leftmost Joker
- Mime: Retrigger all held-in-hand card abilities
- Dusk: Retrigger all played cards on the final hand of the round
- Hack: Retrigger cards with rank 2, 3, 4, or 5
- Seltzer: Retrigger all played cards for the next 10 hands
- Hanging Chad: Retrigger the first played card
- Sock and Buskin: Retrigger all face cards played
- Séance: Playing a specific hand type creates a Spectral card
- Certificate: Gain a random playing card with a random Seal at start of round
- Marble Joker: Add a Stone card to deck when Blind is selected
- Madness: x0.5 Mult on blind start; destroy a random Joker on blind start
- DNA: First hand played each round, create a copy of the first played card
- Perkeo: Creates a Negative copy of one random consumable at end of shop
- Chicot: Disables Boss Blind effect

**CATEGORY 7: Blueprint and Brainstorm (special)**

Blueprint and Brainstorm are special because they COPY the ability of another Joker. Implementation requirement:
- Blueprint: at every activation point, check the Joker immediately to its right in the `jokers` list. Execute that Joker's effect instead of its own. If the Joker to the right is another Blueprint, recursively resolve until a non-Blueprint Joker is found or the chain ends.
- Brainstorm: same as Blueprint but always copies `jokers[0]` (the leftmost Joker).
- If Blueprint is the rightmost Joker (nothing to its right), it does nothing.
- If Brainstorm copies itself (it IS the leftmost), it does nothing.

### 5.4 — Joker Data File

**File: `data/joker_data.json`**

Create a JSON file containing all 150 Jokers with the following schema per entry:

```json
{
    "id": 0,
    "name": "Joker",
    "description": "+4 Mult",
    "rarity": "common",
    "cost": 2,
    "activation": "independent",
    "effect_type": "flat_mult",
    "effect_value": 4,
    "condition": null,
    "scaling": false
}
```

Populate this from the Balatro Wiki. Every Joker must be present.

### 5.5 — Write Joker Tests

Create tests for at least:
- 5 flat Jokers confirming correct chip/mult addition
- 3 scaling Jokers confirming value changes over multiple rounds
- 2 multiplicative Jokers confirming correct x multiplication
- All 6 per-card suit Jokers confirming correct suit matching (including Wild)
- Blueprint copying the Joker to its right
- Brainstorm copying the leftmost Joker
- Blueprint → Blueprint chain resolution
- Retrigger Jokers (Mime, Dusk, Hack) confirming correct retrigger counts
- Baron + Red Seal + Steel King held in hand → verify exponential mult

---

## 6. PHASE 5: GAME ENGINE — CONSUMABLES, VOUCHERS, AND TAGS

### 6.1 — Tarot Cards

**File: `src/balatro/engine/consumables.py`**

There are 22 Tarot cards. Each modifies cards in the deck or hand. Implement a `TarotHandler` for each:

Key Tarots to implement:
- **The Fool**: Creates copy of last Tarot/Planet used (excluding itself)
- **The Magician**: Enhances 1-2 selected cards with Lucky
- **The High Priestess**: Creates up to 2 random Planet cards
- **The Empress**: Enhances 1-2 selected cards with Mult
- **The Emperor**: Creates up to 2 random Tarot cards
- **The Hierophant**: Enhances 1-2 selected cards with Bonus
- **The Lovers**: Enhances 1 selected card with Wild
- **The Chariot**: Enhances 1 selected card with Steel
- **Justice**: Enhances 1 selected card with Glass
- **The Hermit**: Doubles money held (up to $20)
- **Wheel of Fortune**: 1/4 chance to add Foil, Holo, or Polychrome to a random Joker
- **Strength**: Increases rank of up to 2 selected cards by 1
- **The Hanged Man**: Destroys up to 2 selected cards
- **Death**: Transforms left selected card into right selected card (copies suit/rank/enhancement)
- **Temperance**: Gives money equal to total sell value of Jokers (max $50)
- **The Devil**: Enhances 1 selected card with Gold
- **The Tower**: Enhances 1 selected card with Stone
- **The Star**: Changes suit of up to 3 cards to Diamond
- **The Moon**: Changes suit of up to 3 cards to Club
- **The Sun**: Changes suit of up to 3 cards to Heart
- **Judgement**: Creates a random Joker
- **The World**: Changes suit of up to 3 cards to Spade

### 6.2 — Planet Cards

There are 12 Planet cards, one per base hand type (excluding Flush House, Flush Five, Five of a Kind which use special Spectral-created Planets). Each Planet card:
1. Increases the level of its target hand type by 1
2. Adds the `chips_per_level` to the hand's base chips
3. Adds the `mult_per_level` to the hand's base mult

Planet cards: Mercury (Pair), Venus (Three of a Kind), Earth (Full House), Mars (Four of a Kind), Jupiter (Flush), Saturn (Straight), Uranus (Two Pair), Neptune (Straight Flush), Pluto (High Card), Planet X (Five of a Kind), Ceres (Flush House), Eris (Flush Five).

### 6.3 — Spectral Cards

There are 18 Spectral cards with powerful but risky effects:
- Familiar: Destroy 1 random card, add 3 random face cards
- Grim: Destroy 1 random card, add 2 random Aces
- Incantation: Destroy 1 random card, add 4 random numbered cards (2-10)
- Talisman: Add Gold Seal to 1 selected card
- Aura: Add Foil, Holo, or Polychrome to 1 selected card
- Wraith: Creates a random Rare Joker, sets money to $0
- Sigil: Converts all cards in hand to a single random suit
- Ouija: Converts all cards in hand to a single random rank, -1 hand size
- Ectoplasm: Add Negative to a random Joker, -1 hand size
- Immolate: Destroys 5 random cards, gain $20
- Ankh: Creates copy of a random Joker, destroys all other Jokers
- Hex: Add Polychrome to a random Joker, destroys all other Jokers (Legendary? No — confirms only one survives but it gets Polychrome)
- Trance: Add Blue Seal to 1 selected card
- Medium: Add Purple Seal to 1 selected card
- Cryptid: Creates 2 copies of 1 selected card
- The Soul: Creates a Legendary Joker
- Black Hole: Upgrades every hand type by 1 level

### 6.4 — Vouchers

**File: `src/balatro/engine/vouchers.py`**

Implement all vouchers as permanent run modifiers. There are ~32 vouchers in two tiers (base + upgrade). Key vouchers:

**Economy:**
- Seed Money: Raise interest cap to $10
- Money Tree (upgrade): Raise interest cap to $20

**Shop:**
- Hone: Foil, Holo, Polychrome appear 2x more often
- Glow Up (upgrade): 4x more often
- Reroll Surplus: Rerolls cost $3
- Reroll Glut (upgrade): Rerolls cost $2
- Clearance Sale: All shop items 25% off
- Liquidation (upgrade): 50% off

**Cards:**
- Crystal Ball: +1 consumable slot
- Omen Globe (upgrade): Spectral cards can appear in Arcana packs

**Game Modifiers:**
- Grabber: +1 hand per round
- Nacho Tong (upgrade): +1 hand per round (total +2)
- Wasteful: +1 discard per round
- Recyclomancy (upgrade): +1 discard per round (total +2)
- Paint Brush: +1 hand size
- Palette (upgrade): +1 hand size (total +2)

**Scoring:**
- Observatory: Planet cards in consumable slots give x1.5 Mult if held when matching hand is played
- Telescope: First Celestial Pack always contains the player's most played hand type Planet

### 6.5 — Tags

**File: `src/balatro/engine/tags.py`**

Tags are earned by skipping Small or Big blinds. Implement all tag effects:
- Uncommon Tag: Free Uncommon Joker in next shop
- Rare Tag: Free Rare Joker in next shop
- Negative Tag: Next base shop Joker is Negative
- Foil/Holo/Polychrome Tag: Next base shop Joker has that edition
- Investment Tag: $25 bonus after next Boss Blind
- Voucher Tag: Free voucher in next shop
- Boss Tag: Reroll Boss Blind
- Standard/Charm/Meteor/Buffoon/Ethereal Tag: Free pack of that type
- Coupon Tag: All shop items free in next shop
- Double Tag: Double the next tag earned
- Juggle Tag: +3 hand size for the next round
- D6 Tag: Free rerolls in next shop
- Top-up Tag: Fill Joker slots with Common Jokers
- Orbital Tag: Upgrade most played hand type
- Economy Tag: Double money (max $40)

---

## 7. PHASE 6: GAME ENGINE — SHOP, ECONOMY, AND BOSS BLINDS

### 7.1 — Economy System

**File: `src/balatro/engine/economy.py`**

```python
class EconomyManager:
    """Handles all money operations in a run."""

    def calculate_end_of_round_payout(self, state: GameState, blind_type: BlindType) -> int:
        """Calculate total money earned after clearing a blind."""
        payout = 0

        # Base blind reward
        payout += BLIND_REWARDS[blind_type.name]

        # Interest: $1 per $5 held, capped at interest_cap
        interest = min(state.money // INTEREST_THRESHOLD, state.interest_cap)
        payout += interest

        # Remaining hands bonus: $1 per unused hand
        payout += state.hands_remaining

        # Joker end-of-round effects (Golden Joker, etc.)
        for joker in state.jokers:
            payout += self._get_joker_end_of_round_money(joker, state)

        # Gold cards in hand: $3 per Gold card held
        for card in state.hand:
            if card.enhancement == Enhancement.GOLD:
                payout += 3

        return payout
```

### 7.2 — Shop Generation

**File: `src/balatro/engine/shop.py`**

The shop must generate deterministically from the run's seed. Implement:

```python
class ShopGenerator:
    """Generates shop contents using seeded RNG."""

    def generate_shop(self, state: GameState, rng: SeededRNG) -> ShopState:
        """Generate shop offerings for the current round."""
        shop = ShopState()

        # Slot 1-2 (or more with Telescope voucher): Card slots
        for _ in range(state.shop_card_slots):
            item = self._generate_shop_item(state, rng)
            shop.card_slots.append(item)

        # Booster pack slots (1-2)
        for _ in range(BOOSTER_PACK_SLOTS):
            pack = self._generate_booster_pack(state, rng)
            shop.pack_slots.append(pack)

        # Voucher slot (1, always present)
        voucher = self._generate_voucher(state, rng)
        shop.voucher_slot = voucher

        return shop

    def _generate_shop_item(self, state: GameState, rng: SeededRNG) -> ShopItem:
        """Generate a single shop item (Joker, Tarot, Planet, or Playing Card)."""
        # Determine item type probabilistically
        # Then select specific item from that pool based on rarity weights
        # Apply price modifiers (Clearance Sale, Liquidation)

    def reroll_shop(self, state: GameState, rng: SeededRNG) -> ShopState:
        """Reroll all card slots (not vouchers or packs)."""
        # Deduct reroll cost from money
        # Regenerate card slots only
```

### 7.3 — Boss Blinds

**File: `src/balatro/engine/boss_blinds.py`**

Implement all Boss Blind effects as event listeners that modify game behavior during the Blind phase. There are approximately 30 Boss Blinds. Each must:

1. Register its effect when the blind begins
2. Deregister its effect when the blind ends
3. Be suppressible by the Chicot Joker

Key Boss Blinds:

```python
class BossBlindHandler:
    """Base class for Boss Blind effects."""

    def activate(self, state: GameState, event_bus: EventBus) -> None:
        """Apply the boss blind's effect."""

    def deactivate(self, state: GameState, event_bus: EventBus) -> None:
        """Remove the boss blind's effect."""

# Examples:
# The Hook: After playing a hand, discard 2 random cards from hand
# The Ox: Playing a hand type matching the most played hand sets money to $0
# The House: All cards dealt face down (hidden from player — for CV pipeline, not relevant for engine)
# The Wall: Blind size is doubled
# The Wheel: 1/7 cards are drawn face down
# The Arm: Decreases level of played hand type by 1
# The Club: All Club cards are debuffed (no scoring)
# The Fish: Cards drawn face down after each hand played
# The Psychic: Must play 5 cards
# The Goad: All Spade cards are debuffed
# The Water: -1 discard
# The Window: All Diamond cards are debuffed
# The Manacle: -1 hand size
# The Eye: No hand type can be repeated
# The Mouth: Only play one hand type this round
# The Plant: All face cards are debuffed
# The Serpent: After playing or discarding, draw 3 extra cards
# The Pillar: Cards played previously this ante are debuffed
# The Needle: Only 1 hand this round
# The Flint: Base Chips and Mult are halved
# The Mark: All face cards drawn face down
# The Head: All Heart cards are debuffed
# Cerulean Bell: 1 card is forced selected each hand
# Amber Acorn: Jokers are rearranged (randomized)
# Verdant Leaf: All cards are debuffed until 1 Joker is sold
# Violet Vessel: Very large blind requirement
# Crimson Heart: 1 random Joker disabled each hand
```

---

## 8. PHASE 7: GAME ENGINE — DECK IMPLEMENTATIONS

**File: `src/balatro/engine/deck.py`**

Each deck must implement:
1. A deck construction method (what cards are in the starting deck)
2. Any starting bonuses (vouchers, consumables, money)
3. Any persistent rule modifications

```python
class DeckBuilder:
    """Constructs starting decks and applies deck-specific rules."""

    def build_deck(self, deck_type: DeckType) -> tuple[list[Card], DeckModifiers]:
        """Return the starting deck and any rule modifications."""
        match deck_type:
            case DeckType.RED:
                return self._standard_52(), DeckModifiers(extra_discards=1)
            case DeckType.BLUE:
                return self._standard_52(), DeckModifiers(extra_hands=1)
            case DeckType.YELLOW:
                return self._standard_52(), DeckModifiers(extra_money=10)
            case DeckType.GREEN:
                return self._standard_52(), DeckModifiers(
                    no_interest=True,
                    money_per_remaining_hand=1,
                    money_per_remaining_discard=1,
                    money_loss_per_discard_used=1
                )
            case DeckType.BLACK:
                return self._standard_52(), DeckModifiers(extra_joker_slots=1, fewer_hands=1)
            case DeckType.MAGIC:
                return self._standard_52(), DeckModifiers(
                    starting_voucher="Crystal Ball",
                    starting_consumables=[("The Fool", "Tarot"), ("The Fool", "Tarot")]
                )
            case DeckType.NEBULA:
                return self._standard_52(), DeckModifiers(
                    starting_voucher="Telescope",
                    fewer_consumable_slots=1
                )
            case DeckType.GHOST:
                return self._standard_52(), DeckModifiers(
                    spectral_cards_in_arcana=True,
                    starting_consumable=("Hex", "Spectral")
                )
            case DeckType.ABANDONED:
                return self._no_face_cards_deck(), DeckModifiers()
            case DeckType.CHECKERED:
                return self._checkered_deck(), DeckModifiers()
            case DeckType.ANAGLYPH:
                return self._standard_52(), DeckModifiers(double_tag_on_boss=True)
            case DeckType.PAINTED:
                return self._standard_52(), DeckModifiers(extra_hand_size=2, fewer_joker_slots=1)
            case DeckType.PLASMA:
                return self._standard_52(), DeckModifiers(plasma_scoring=True, ante_scaling_x2=True)
            case DeckType.ERRATIC:
                return self._erratic_deck(), DeckModifiers()
            case DeckType.ZODIAC:
                return self._standard_52(), DeckModifiers(
                    starting_vouchers=["Telescope", "Overstock", "Crystal Ball"]
                )

    def _standard_52(self) -> list[Card]:
        """Build a standard 52-card deck."""
        cards = []
        for suit in Suit:
            for rank in Rank:
                cards.append(Card(rank=rank, suit=suit))
        return cards

    def _no_face_cards_deck(self) -> list[Card]:
        """Abandoned Deck: no J, Q, K."""
        return [c for c in self._standard_52()
                if c.rank not in (Rank.JACK, Rank.QUEEN, Rank.KING)]

    def _checkered_deck(self) -> list[Card]:
        """Checkered Deck: 26 Spades + 26 Hearts."""
        cards = []
        for rank in Rank:
            cards.append(Card(rank=rank, suit=Suit.SPADES))
            cards.append(Card(rank=rank, suit=Suit.SPADES))
            cards.append(Card(rank=rank, suit=Suit.HEARTS))
            cards.append(Card(rank=rank, suit=Suit.HEARTS))
        return cards  # Note: 13 ranks × 2 copies × 2 suits = 52

    def _erratic_deck(self, rng: SeededRNG) -> list[Card]:
        """Erratic Deck: 52 cards with random ranks and suits."""
        cards = []
        for _ in range(52):
            rank = rng.choice(list(Rank))
            suit = rng.choice(list(Suit))
            cards.append(Card(rank=rank, suit=suit))
        return cards
```

---

## 9. PHASE 8: GAME ENGINE — SEED SYSTEM AND DETERMINISTIC RNG

**File: `src/balatro/engine/rng.py`**

### 9.1 — Seeded RNG

Balatro uses seeded pseudorandom number generation. For reproducibility, implement a wrapper around a deterministic PRNG:

```python
import random

class SeededRNG:
    """Deterministic PRNG for reproducible game states."""

    def __init__(self, seed: int):
        self.seed = seed
        self._rng = random.Random(seed)

    def random(self) -> float:
        """Return a float in [0.0, 1.0)."""
        return self._rng.random()

    def randint(self, a: int, b: int) -> int:
        """Return a random integer in [a, b] inclusive."""
        return self._rng.randint(a, b)

    def choice(self, seq: list) -> Any:
        """Return a random element from a sequence."""
        return self._rng.choice(seq)

    def shuffle(self, seq: list) -> None:
        """Shuffle a list in place."""
        self._rng.shuffle(seq)

    def sample(self, population: list, k: int) -> list:
        """Return k unique random elements."""
        return self._rng.sample(population, k)

    def weighted_choice(self, options: list, weights: list[float]) -> Any:
        """Return a weighted random choice."""
        total = sum(weights)
        r = self._rng.random() * total
        cumulative = 0.0
        for option, weight in zip(options, weights):
            cumulative += weight
            if r <= cumulative:
                return option
        return options[-1]  # fallback

    def fork(self, label: str) -> "SeededRNG":
        """Create a child RNG for a specific subsystem (shop, packs, etc.)."""
        child_seed = hash((self.seed, label)) & 0xFFFFFFFF
        return SeededRNG(child_seed)
```

### 9.2 — RNG Usage Rules

- The master RNG is initialized with the run seed
- Fork separate RNGs for: deck shuffle, shop generation, pack contents, boss blind selection, Lucky card checks, Glass card destruction checks
- Every random decision in the engine MUST go through the SeededRNG, never Python's global `random` module
- This ensures identical seeds produce identical runs

**Test:** Create two game loops with the same seed and verify they produce byte-identical game states after 10 actions.

---

## 10. PHASE 9: GYMNASIUM ENVIRONMENT WRAPPER

**File: `src/balatro/env/balatro_env.py`**

### 10.1 — Environment Class

```python
import gymnasium as gym
from gymnasium import spaces
import numpy as np

class BalatroEnv(gym.Env):
    """Gymnasium environment wrapping the Balatro engine."""

    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(
        self,
        deck_type: DeckType = DeckType.RED,
        seed: int | None = None,
        stake: Stake = Stake.WHITE,
        render_mode: str | None = None,
    ):
        super().__init__()
        self.deck_type = deck_type
        self.stake = stake
        self.render_mode = render_mode

        # Define spaces
        self.observation_space = self._build_observation_space()
        self.action_space = self._build_action_space()

    def _build_observation_space(self) -> spaces.Dict:
        """Build the structured observation space."""
        return spaces.Dict({
            # Cards in hand: 8 slots × 33 features per card
            # (13 rank + 4 suit + 8 enhancement + 4 edition + 4 seal)
            "hand": spaces.MultiBinary(8 * 33),

            # Joker slots: 5 slots × 159 features per joker
            # (150 joker_id + 4 edition + 5 position)
            "jokers": spaces.MultiBinary(5 * 159),

            # Consumables: 2 slots × 52 features
            "consumables": spaces.MultiBinary(2 * 52),

            # Deck composition: 52-card frequency vector
            "deck_composition": spaces.Box(0, 4, shape=(52,), dtype=np.float32),

            # Economy and game status (normalized floats)
            "status": spaces.Box(0, 1, shape=(15,), dtype=np.float32),
            # [money/200, ante/8, blind_target_log, hands_remaining/10,
            #  discards_remaining/8, hand_size/12, current_score_log,
            #  interest_cap/20, round_number/50,
            #  is_small_blind, is_big_blind, is_boss_blind,
            #  game_phase_blind, game_phase_shop, game_phase_select]

            # Active boss blind: one-hot of 30
            "boss_blind": spaces.MultiBinary(30),

            # Hand levels: 13 hand types × 1 level value (normalized)
            "hand_levels": spaces.Box(0, 1, shape=(13,), dtype=np.float32),

            # Active vouchers: multi-hot of ~32
            "vouchers": spaces.MultiBinary(32),

            # Shop offerings (when in shop phase)
            "shop": spaces.MultiBinary(362),

            # Deck type: one-hot of 15
            "deck_type_encoding": spaces.MultiBinary(15),
        })

    def _build_action_space(self) -> spaces.Discrete:
        """Build the discrete action space with dynamic masking."""
        # Total action space covers all possible actions across all phases:
        # HAND phase:
        #   - Play combinations: C(8,1) + C(8,2) + C(8,3) + C(8,4) + C(8,5) = 218 play actions
        #   - Discard combinations: same 218 discard actions
        #   - Total hand actions: 436
        # BLIND_SELECT phase:
        #   - Play blind: 1
        #   - Skip blind: 1
        #   - Total: 2
        # SHOP phase:
        #   - Buy slot 0-4: 5
        #   - Sell joker 0-4: 5
        #   - Reroll: 1
        #   - Use consumable 0-1 (on various targets): ~20
        #   - Rearrange jokers: 20 (swap pairs)
        #   - Exit shop: 1
        #   - Total: ~52
        # PACK_OPEN phase:
        #   - Select card 0-4: 5
        #   - Skip pack: 1
        #   - Total: 6
        #
        # Grand total: ~496 discrete actions
        return spaces.Discrete(496)

    def reset(self, seed=None, options=None) -> tuple[dict, dict]:
        """Reset the environment for a new run."""
        if seed is not None:
            self._seed = seed
        else:
            self._seed = np.random.randint(0, 2**31)

        self.game = GameLoop(self.deck_type, self._seed, self.stake)
        state = self.game.initialize_run()
        obs = self._encode_observation(state)
        info = {"action_mask": self._compute_action_mask(state)}
        return obs, info

    def step(self, action: int) -> tuple[dict, float, bool, bool, dict]:
        """Execute an action and return (obs, reward, terminated, truncated, info)."""
        decoded_action = self._decode_action(action)
        state, raw_reward, done, step_info = self.game.step(decoded_action)
        obs = self._encode_observation(state)
        shaped_reward = self.reward_shaper.compute(state, raw_reward, done)
        info = {
            "action_mask": self._compute_action_mask(state),
            **step_info,
        }
        return obs, shaped_reward, done, False, info

    def _compute_action_mask(self, state: GameState) -> np.ndarray:
        """Return binary mask over all 496 actions. 1 = legal, 0 = illegal."""
        mask = np.zeros(496, dtype=np.int8)
        legal_actions = self.game.get_legal_actions()
        for action in legal_actions:
            action_idx = self._encode_action(action)
            mask[action_idx] = 1
        return mask

    def _encode_observation(self, state: GameState) -> dict:
        """Convert GameState to observation tensor dict."""
        # Implementation: encode each component per the observation space spec

    def _decode_action(self, action_idx: int) -> dict:
        """Convert action index to engine action dict."""
        # Implementation: map index to (phase, action_type, targets)

    def _encode_action(self, action_dict: dict) -> int:
        """Convert engine action dict to action index."""
        # Inverse of _decode_action
```

### 10.2 — Observation Encoding Details

**File: `src/balatro/env/observation.py`**

Implement encoding functions for each observation component. Key rules:
- All continuous values must be normalized to [0, 1]
- Money: divide by 200 (practical max)
- Blind targets: use `log10(target) / 10` to handle exponential scaling
- Current score during a blind: same log scaling
- Hand levels: `level / 20` (levels rarely exceed 15-20)
- Categorical variables: one-hot or multi-hot encoding

### 10.3 — Reward Shaping

**File: `src/balatro/env/reward.py`**

Implement potential-based reward shaping:

```python
class RewardShaper:
    """Dense reward shaping using potential-based method."""

    def __init__(self, knowledge_base: KnowledgeBase):
        self.kb = knowledge_base
        self.gamma = 0.99
        self.prev_potential = 0.0

    def compute(self, state: GameState, env_reward: float, done: bool) -> float:
        """Compute shaped reward: R = r_env + γΦ(s') - Φ(s)"""
        current_potential = self._potential(state)
        shaped = env_reward + self.gamma * current_potential - self.prev_potential
        self.prev_potential = current_potential
        return shaped

    def _potential(self, state: GameState) -> float:
        """Evaluate state desirability based on heuristic knowledge."""
        phi = 0.0

        # Economy health: reward maintaining interest threshold
        threshold = state.interest_cap * INTEREST_THRESHOLD
        if state.money >= threshold:
            phi += 5.0
        else:
            phi -= (threshold - state.money) * 0.1

        # Joker quality: sum of tier scores
        for joker in state.jokers:
            tier_score = self.kb.get_joker_tier_score(joker.name)
            phi += tier_score

        # Ante progression: reward for being further in the run
        phi += state.current_ante * 10.0

        # Multiplicative scaling: reward having xMult sources
        x_mult_count = sum(1 for j in state.jokers
                          if self.kb.is_multiplicative_joker(j.name))
        phi += x_mult_count * 8.0

        # Hand level investment: reward focused upgrading
        max_hand_level = max(hl.level for hl in state.hand_levels.values())
        phi += max_hand_level * 3.0

        return phi
```

**Environmental rewards:**
- Defeating a blind: +1.0
- Defeating Ante 8 (winning the run): +100.0
- Losing the run (game over): -10.0
- All other actions: 0.0

---

## 11. PHASE 10: COMPUTER VISION PIPELINE

### 11.1 — Screen Capture

**File: `src/balatro/vision/capture.py`**

```python
"""Low-latency screen capture for live Balatro gameplay."""

import platform

class ScreenCapture:
    """Captures the Balatro game window at high frame rates."""

    def __init__(self, target_fps: int = 30):
        self.target_fps = target_fps
        self._backend = self._select_backend()

    def _select_backend(self):
        """Select the best capture backend for the platform."""
        system = platform.system()
        if system == "Windows":
            # Use mss (wraps Desktop Duplication API on Windows)
            import mss
            return mss.mss()
        elif system == "Linux":
            import mss
            return mss.mss()
        elif system == "Darwin":
            import mss
            return mss.mss()

    def capture_frame(self) -> np.ndarray:
        """Capture and return the current game frame as a numpy array."""
        # Find the Balatro window
        # Capture only that region
        # Return as BGR numpy array

    def find_game_window(self) -> tuple[int, int, int, int]:
        """Locate the Balatro game window and return (x, y, width, height)."""
        # Platform-specific window finding
```

Install: `uv add mss opencv-python`

### 11.2 — Screen Regions

**File: `src/balatro/vision/regions.py`**

Define pixel-coordinate regions of interest (ROIs) for a standard 1920x1080 resolution Balatro window. These must be calibrated to the game's UI layout.

```python
"""Screen region definitions for Balatro UI elements."""

@dataclass
class ScreenRegion:
    x: int
    y: int
    width: int
    height: int

# Define ROIs for each game element at 1920x1080
# These are approximate — calibration script should refine them
REGIONS = {
    "hand_area":        ScreenRegion(300, 750, 1320, 200),
    "joker_rack":       ScreenRegion(300, 100, 1320, 150),
    "score_display":    ScreenRegion(50, 300, 200, 50),
    "blind_target":     ScreenRegion(50, 360, 200, 50),
    "money_display":    ScreenRegion(50, 450, 150, 40),
    "hands_remaining":  ScreenRegion(50, 500, 100, 30),
    "discards_remaining": ScreenRegion(50, 540, 100, 30),
    "ante_display":     ScreenRegion(50, 250, 100, 30),
    "shop_slots":       ScreenRegion(300, 300, 1320, 300),
    "consumable_slots": ScreenRegion(1600, 300, 250, 200),
    "boss_blind_icon":  ScreenRegion(50, 200, 80, 80),
}
```

**IMPORTANT:** Include a calibration script in `scripts/` that lets the user click corners of key UI elements to auto-generate the regions file for their resolution.

### 11.3 — Object Detection

**File: `src/balatro/vision/detector.py`**

```python
"""YOLO-based entity detection for Balatro game elements."""

from ultralytics import YOLO

class BalatroDetector:
    """Detects cards, Jokers, and UI elements in game frames."""

    def __init__(self, model_path: str = "models/balatro_yolo.pt"):
        self.model = YOLO(model_path)
        # Classes the model must detect:
        # - playing_card (with subclass for rank+suit from top-left index)
        # - joker_card (with subclass for specific Joker artwork)
        # - booster_pack
        # - voucher
        # - tarot_card
        # - planet_card
        # - spectral_card
        # - ui_button (play, discard, reroll, etc.)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run detection on a single frame."""
        results = self.model(frame, conf=0.5)
        return self._parse_results(results)
```

Install: `uv add ultralytics`

**Training data collection:** The `scripts/collect_vision_data.py` script should:
1. Capture screenshots at regular intervals during gameplay
2. Save them with timestamps
3. Support manual annotation later (using Label Studio or similar)

The YOLO model will need to be trained on a custom dataset. Plan for 500-1000 annotated screenshots minimum. The AIRI project's existing dataset on HuggingFace (`proj-airi/games-balatro-2024-entities-detection`) can serve as a starting point.

### 11.4 — OCR Integration

**File: `src/balatro/vision/ocr.py`**

```python
"""OCR for extracting numerical values from the game UI."""

class BalatroOCR:
    """Extracts text/numbers from specific screen regions."""

    def __init__(self):
        # Use PaddleOCR for robustness
        from paddleocr import PaddleOCR
        self.ocr = PaddleOCR(use_angle_cls=False, lang='en', show_log=False)

    def read_number(self, frame: np.ndarray, region: ScreenRegion) -> int | None:
        """Extract a number from a specific screen region."""
        cropped = frame[region.y:region.y+region.height,
                       region.x:region.x+region.width]
        result = self.ocr.ocr(cropped, cls=False)
        # Parse and return integer value
        # Handle comma-separated numbers and scientific notation

    def read_money(self, frame: np.ndarray) -> int | None:
        """Extract current money value."""
        return self.read_number(frame, REGIONS["money_display"])

    def read_score(self, frame: np.ndarray) -> int | None:
        """Extract current score."""
        return self.read_number(frame, REGIONS["score_display"])

    def read_blind_target(self, frame: np.ndarray) -> int | None:
        """Extract blind target score."""
        return self.read_number(frame, REGIONS["blind_target"])
```

Install: `uv add paddleocr paddlepaddle`

### 11.5 — State Parser

**File: `src/balatro/vision/state_parser.py`**

```python
"""Translates vision pipeline output into observation tensors."""

class VisionStateParser:
    """Combines detection, OCR, and template matching into a full state observation."""

    def __init__(self, detector: BalatroDetector, ocr: BalatroOCR):
        self.detector = detector
        self.ocr = ocr

    def parse_frame(self, frame: np.ndarray) -> dict:
        """Parse a game frame into the observation space format."""
        detections = self.detector.detect(frame)
        state = {
            "hand": self._parse_hand(detections, frame),
            "jokers": self._parse_jokers(detections, frame),
            "money": self.ocr.read_money(frame),
            "score": self.ocr.read_score(frame),
            "blind_target": self.ocr.read_blind_target(frame),
            "hands_remaining": self.ocr.read_number(frame, REGIONS["hands_remaining"]),
            "discards_remaining": self.ocr.read_number(frame, REGIONS["discards_remaining"]),
            # ... additional fields
        }
        return self._encode_as_observation(state)
```

---

## 12. PHASE 11: KNOWLEDGE BASE AND HEURISTIC PRIORS

### 12.1 — Joker Tier Rankings

**File: `src/balatro/knowledge/joker_tiers.py`**

Encode competitive tier rankings for all 150 Jokers on a 1-10 scale. These rankings should reflect the current competitive meta from the Balatro community. Multiplicative Jokers and economy Jokers are generally rated highest.

```python
JOKER_TIER_SCORES: dict[str, float] = {
    # S-Tier (9-10): Run-defining Jokers
    "Blueprint": 10.0,
    "Brainstorm": 9.5,
    "Perkeo": 9.5,
    "Triboulet": 9.5,
    "Baron": 9.0,
    "The Idol": 9.0,
    "Hologram": 9.0,
    "Obelisk": 8.5,
    "Steel Joker": 8.5,

    # A-Tier (7-8): Very strong, run-accelerating
    "Mime": 8.0,
    "Hack": 7.5,
    "Dusk": 7.5,
    "Constellation": 7.5,
    "Blackboard": 7.5,
    "The Duo": 7.0,
    "The Trio": 7.0,
    "Bull": 7.0,
    "Bootstraps": 7.0,

    # B-Tier (5-6): Solid role-players
    "Greedy Joker": 5.5,
    "Lusty Joker": 5.5,
    "Scholar": 6.0,
    "Fibonacci": 6.0,
    "Scary Face": 5.0,
    "Even Steven": 5.5,
    "Odd Todd": 5.5,

    # C-Tier (3-4): Situational / early-game only
    "Joker": 3.0,
    "Jolly Joker": 3.5,
    "Sly Joker": 3.0,
    "Half Joker": 3.5,

    # D-Tier (1-2): Generally weak
    "Ice Cream": 2.0,
    "Cavendish": 2.5,
    # ... complete for all 150
}
```

### 12.2 — Economy Benchmarks

**File: `src/balatro/knowledge/economy_rules.py`**

```python
"""Economy heuristics and benchmarks for different game phases."""

ECONOMY_BENCHMARKS = {
    "ante_1_target_money": 10,    # aim for $10 by end of ante 1
    "ante_2_target_money": 20,    # building toward interest threshold
    "ante_3_target_money": 25,    # should be at max interest by now
    "ante_4_target_money": 30,    # maintaining buffer above threshold
    "interest_threshold_base": 25,     # $25 for $5 interest
    "interest_threshold_seed_money": 50,  # with Seed Money
    "interest_threshold_money_tree": 100, # with Money Tree
    "max_spend_per_shop_early": 8,    # don't overspend early
    "max_spend_per_shop_late": 15,    # more flexible late
    "reroll_budget_early": 5,         # max spent on rerolls antes 1-3
    "reroll_budget_late": 10,         # max spent on rerolls antes 5+
}

# When is it worth breaking interest threshold to buy a Joker?
def should_break_threshold(
    joker_tier: float,
    current_money: int,
    current_ante: int,
    threshold: int
) -> bool:
    """Heuristic: break interest only for high-tier Jokers or when desperate."""
    # Never break for C-tier or below
    if joker_tier < 5.0:
        return False
    # Always buy S-tier regardless
    if joker_tier >= 9.0:
        return True
    # In early game, be more conservative
    if current_ante <= 3 and joker_tier < 7.0:
        return False
    # In late game, buy A-tier if we can recover
    if current_ante >= 5 and current_money - threshold >= -10:
        return True
    return False
```

### 12.3 — Deck-Specific Strategy Profiles

**File: `src/balatro/knowledge/deck_profiles.py`**

```python
"""Deck-specific strategic heuristics fed as context to the agent."""

@dataclass
class DeckProfile:
    name: str
    preferred_hand_types: list[HandType]
    avoid_hand_types: list[HandType]
    economy_modifier: str  # "standard", "aggressive", "conservative", "no_interest"
    joker_priority_tags: list[str]  # functional categories to prioritize
    key_vouchers: list[str]
    early_game_notes: str
    scaling_notes: str

DECK_PROFILES: dict[DeckType, DeckProfile] = {
    DeckType.RED: DeckProfile(
        name="Red Deck",
        preferred_hand_types=[HandType.FLUSH, HandType.FULL_HOUSE, HandType.STRAIGHT],
        avoid_hand_types=[],
        economy_modifier="standard",
        joker_priority_tags=["discard_synergy", "scaling"],
        key_vouchers=["Wasteful"],
        early_game_notes="Extra discard gives flexibility. Jokers like Mystic Summit (+15 mult at 0 discards) are excellent.",
        scaling_notes="Standard scaling trajectory. Discards enable more aggressive fishing for specific cards.",
    ),
    DeckType.GREEN: DeckProfile(
        name="Green Deck",
        preferred_hand_types=[HandType.HIGH_CARD, HandType.PAIR],
        avoid_hand_types=[],
        economy_modifier="no_interest",
        joker_priority_tags=["economy", "flat_mult"],
        key_vouchers=[],
        early_game_notes="NO INTEREST. Money comes from unused hands/discards. Play as few hands as possible per blind. Never voluntarily discard.",
        scaling_notes="Must find alternative economy engines. Golden Joker and per-round money Jokers are critical.",
    ),
    DeckType.PLASMA: DeckProfile(
        name="Plasma Deck",
        preferred_hand_types=[HandType.HIGH_CARD, HandType.PAIR],
        avoid_hand_types=[],
        economy_modifier="standard",
        joker_priority_tags=["flat_chips", "flat_mult"],
        key_vouchers=[],
        early_game_notes="Scoring formula averages chips and mult before multiplying. This means raw chip generation (Stone cards, chip Jokers) is as valuable as mult. xMult Jokers are LESS valuable here because the averaging reduces their impact.",
        scaling_notes="Fundamentally different optimization target. Maximize the SUM of chips + mult rather than maximizing their product.",
    ),
    DeckType.ABANDONED: DeckProfile(
        name="Abandoned Deck",
        preferred_hand_types=[HandType.FLUSH, HandType.STRAIGHT, HandType.FOUR_OF_A_KIND],
        avoid_hand_types=[HandType.FULL_HOUSE],
        economy_modifier="standard",
        joker_priority_tags=["number_card_synergy", "scaling"],
        key_vouchers=[],
        early_game_notes="No face cards. Baron, Photograph, Sock and Buskin, Scary Face, Smiley Face are all useless. Focus on number-based strategies. Straights are easier because the deck is thinner.",
        scaling_notes="Deck thinning starts naturally. Flush builds are strong because removing 12 cards makes suits more concentrated.",
    ),
    DeckType.CHECKERED: DeckProfile(
        name="Checkered Deck",
        preferred_hand_types=[HandType.FLUSH, HandType.FLUSH_HOUSE, HandType.FLUSH_FIVE],
        avoid_hand_types=[],
        economy_modifier="standard",
        joker_priority_tags=["flush_synergy", "suit_specific"],
        key_vouchers=[],
        early_game_notes="Only Spades and Hearts. Flushes are nearly guaranteed every hand. Invest heavily in Flush planet upgrades. Greedy/Lusty Joker are strong here.",
        scaling_notes="Flush builds are the natural path. Late game, pursue Flush House or Flush Five if deck manipulation allows.",
    ),
    # ... implement all 15 deck profiles
}
```

### 12.4 — Hand Scaling Curves

**File: `src/balatro/knowledge/hand_scaling.py`**

```python
"""Precomputed scaling curves for hand types at various Planet levels."""

def compute_hand_value_at_level(hand_type: HandType, level: int) -> tuple[int, int]:
    """Return (chips, mult) for a hand type at a given Planet level."""
    base = HAND_BASE_VALUES[hand_type.name]
    chips = base[0] + (level - 1) * base[2]
    mult = base[1] + (level - 1) * base[3]
    return chips, mult

# Precompute recommended investment levels per ante
RECOMMENDED_HAND_LEVELS: dict[int, int] = {
    1: 1,   # no upgrades needed
    2: 2,   # 1 planet card
    3: 3,   # 2 planet cards
    4: 4,
    5: 6,
    6: 8,
    7: 10,
    8: 12,
}
```

---

## 13. PHASE 12: REINFORCEMENT LEARNING AGENT ARCHITECTURE

### 13.1 — Network Architecture

**File: `src/balatro/agent/networks.py`**

```python
"""Neural network architectures for the Balatro agent."""

import torch
import torch.nn as nn

class BalatroActorCritic(nn.Module):
    """Shared backbone with separate policy and value heads."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 512,
        n_layers: int = 4,
    ):
        super().__init__()

        # Shared feature extractor
        layers = []
        in_dim = obs_dim
        for _ in range(n_layers - 1):
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
            ])
            in_dim = hidden_dim
        self.backbone = nn.Sequential(*layers)

        # Policy head (actor)
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

        # Value head (critic)
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs: torch.Tensor, action_mask: torch.Tensor | None = None):
        features = self.backbone(obs)
        logits = self.policy_head(features)

        # Apply action mask: set illegal actions to -inf
        if action_mask is not None:
            logits = logits.masked_fill(action_mask == 0, float("-inf"))

        value = self.value_head(features)
        return logits, value.squeeze(-1)
```

### 13.2 — Hierarchical Agent Structure

**File: `src/balatro/agent/tactical_agent.py`**

The Tactical Agent handles the HAND phase exclusively:
- Inputs: hand cards, Joker state, current score vs target, hands/discards remaining, deck composition
- Outputs: action selection from the HAND phase action subset (play or discard specific card combinations)
- Reward: intermediate scoring rewards (how much closer did this hand get to the blind target?)

**File: `src/balatro/agent/strategic_agent.py`**

The Strategic Agent handles BLIND_SELECT, SHOP, and PACK_OPEN phases:
- Inputs: full game state including economy, Joker rack, ante progression, available shop items
- Outputs: action selection from the SHOP/SELECT/PACK action subsets
- Reward: long-horizon shaping (economy health, Joker quality, ante progression)

### 13.3 — PPO Implementation

**File: `src/balatro/agent/ppo.py`**

Implement Proximal Policy Optimization with:
- Clipped surrogate objective (clip ratio ε = 0.2)
- Generalized Advantage Estimation (GAE, λ = 0.95)
- Value function clipping
- Entropy bonus (coefficient 0.01, annealed over training)
- Action masking integrated into the policy sampling
- Gradient clipping (max_grad_norm = 0.5)
- Learning rate: 3e-4 with cosine annealing

```python
class PPOTrainer:
    """PPO training loop for the Balatro agent."""

    def __init__(
        self,
        env: BalatroEnv,
        network: BalatroActorCritic,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_ratio: float = 0.2,
        entropy_coeff: float = 0.01,
        value_coeff: float = 0.5,
        max_grad_norm: float = 0.5,
        n_epochs: int = 4,
        batch_size: int = 64,
        n_steps: int = 2048,
    ):
        self.env = env
        self.network = network
        self.optimizer = torch.optim.Adam(network.parameters(), lr=lr)
        # ... store hyperparameters

    def collect_rollout(self) -> RolloutBuffer:
        """Collect n_steps of experience using current policy."""
        # Run policy in environment, collecting:
        # observations, actions, rewards, values, log_probs, dones, action_masks

    def compute_gae(self, buffer: RolloutBuffer) -> None:
        """Compute Generalized Advantage Estimation."""
        # Standard GAE computation

    def update(self, buffer: RolloutBuffer) -> dict:
        """Run n_epochs of PPO updates on collected rollout."""
        # For each epoch:
        #   For each minibatch:
        #     Compute ratio = new_prob / old_prob
        #     Clipped surrogate loss
        #     Value loss
        #     Entropy bonus
        #     Total loss = policy_loss + value_coeff * value_loss - entropy_coeff * entropy
        #     Backprop with gradient clipping

    def train(self, total_timesteps: int) -> None:
        """Main training loop."""
        timesteps = 0
        while timesteps < total_timesteps:
            buffer = self.collect_rollout()
            self.compute_gae(buffer)
            metrics = self.update(buffer)
            timesteps += self.n_steps
            # Log metrics to tensorboard/wandb
```

### 13.4 — Training Script

**File: `scripts/train.py`**

```python
"""Main training entrypoint."""

import argparse
from balatro.env.balatro_env import BalatroEnv
from balatro.agent.networks import BalatroActorCritic
from balatro.agent.ppo import PPOTrainer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deck", type=str, default="red")
    parser.add_argument("--total-timesteps", type=int, default=10_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--log-dir", type=str, default="runs/")
    args = parser.parse_args()

    env = BalatroEnv(deck_type=DeckType[args.deck.upper()], seed=args.seed)
    obs_dim = sum(space.shape[0] if hasattr(space, 'shape')
                  else space.n for space in env.observation_space.spaces.values())
    network = BalatroActorCritic(obs_dim=obs_dim, action_dim=env.action_space.n)
    trainer = PPOTrainer(env=env, network=network, lr=args.lr)
    trainer.train(total_timesteps=args.total_timesteps)

if __name__ == "__main__":
    main()
```

---

## 14. PHASE 13: EVALUATION AND INTERPRETABILITY FRAMEWORK

### 14.1 — Seeded Benchmark Runner

**File: `src/balatro/evaluation/benchmark.py`**

```python
class BenchmarkRunner:
    """Run seeded evaluations across all 15 decks."""

    def __init__(self, agent, n_seeds: int = 100):
        self.agent = agent
        self.n_seeds = n_seeds
        self.seeds = list(range(n_seeds))

    def run_full_benchmark(self) -> BenchmarkResults:
        """Run the agent across all decks and seeds."""
        results = {}
        for deck_type in DeckType:
            deck_results = []
            for seed in self.seeds:
                env = BalatroEnv(deck_type=deck_type, seed=seed)
                result = self._run_single_game(env)
                deck_results.append(result)
            results[deck_type] = deck_results
        return BenchmarkResults(results)

    def run_best_of_five(self, deck_type: DeckType, seeds: list[int]) -> MatchResult:
        """Run a best-of-five match on specified seeds."""
        assert len(seeds) == 5
        wins = 0
        for seed in seeds:
            env = BalatroEnv(deck_type=deck_type, seed=seed)
            result = self._run_single_game(env)
            if result.won:
                wins += 1
        return MatchResult(wins=wins, losses=5-wins, won_match=wins >= 3)
```

### 14.2 — Interpretability

**File: `src/balatro/evaluation/interpretability.py`**

```python
"""SHAP and LIME integration for decision interpretability."""

class DecisionExplainer:
    """Explains agent decisions using SHAP values."""

    def __init__(self, network: BalatroActorCritic):
        self.network = network

    def explain_action(
        self,
        observation: dict,
        action_taken: int,
        n_background: int = 100,
    ) -> dict:
        """Generate SHAP explanation for a specific decision."""
        import shap
        # Create explainer with background dataset
        # Compute SHAP values for the taken action
        # Return feature attributions mapped to human-readable state components

    def explain_with_lime(
        self,
        observation: dict,
        action_taken: int,
    ) -> dict:
        """Generate LIME explanation for a specific decision."""
        from lime.lime_tabular import LimeTabularExplainer
        # Create local surrogate model
        # Return simplified decision rules
```

Install: `uv add shap lime`

---

## 15. PHASE 14: INTEGRATION, CLI, AND DEPLOYMENT

### 15.1 — Live Play Integration

**File: `scripts/play_live.py`**

```python
"""Run the trained agent against the live Balatro game."""

class LivePlayer:
    """Integrates vision pipeline with trained agent for live play."""

    def __init__(self, model_path: str):
        self.vision = VisionStateParser(BalatroDetector(), BalatroOCR())
        self.capture = ScreenCapture()
        self.agent = self._load_agent(model_path)

    def run(self):
        """Main loop: capture → parse → decide → display recommendation."""
        while True:
            frame = self.capture.capture_frame()
            observation = self.vision.parse_frame(frame)
            action, explanation = self.agent.decide(observation)
            self._display_recommendation(action, explanation)
            # Wait for next frame
```

### 15.2 — Build Order Summary

Execute the phases in this order. Do not start a phase until all tests from the previous phase pass.

1. **Phase 1** (models.py, constants.py) → run test_models.py
2. **Phase 2** (events.py, state.py, game_loop.py skeleton) → run test_game_loop.py basics
3. **Phase 3** (hand_evaluator.py, scoring.py) → run test_hand_evaluator.py, test_scoring.py
4. **Phase 4** (jokers.py, joker_registry.py) → run test_jokers.py
5. **Phase 5** (consumables.py, vouchers.py, tags.py) → run test_consumables.py
6. **Phase 6** (shop.py, economy.py, boss_blinds.py) → run test_shop.py, test_economy.py, test_boss_blinds.py
7. **Phase 7** (deck.py) → integration test: run a full seeded game to completion
8. **Phase 8** (rng.py) → test seed reproducibility
9. **Phase 9** (balatro_env.py, observation.py, action_space.py, reward.py) → test env reset/step cycle
10. **Phase 10** (vision pipeline) → test on screenshots
11. **Phase 11** (knowledge base) → verify tier data completeness
12. **Phase 12** (agent, PPO, training) → run a short training loop
13. **Phase 13** (evaluation, interpretability) → run benchmark on random agent
14. **Phase 14** (integration, CLI) → end-to-end test

---

## APPENDIX A: SCORING MATHEMATICS REFERENCE

### Base Scoring Formula

$$\text{Total Score} = \text{Chips} \times \text{Mult}$$

Where Chips and Mult are accumulated through the four-stage activation sequence.

### Retrigger Formula

For a card with $N_{retrigger}$ total retriggers, the card's scoring sequence executes $1 + N_{retrigger}$ times. Each execution applies:
- Base chips
- Enhancement effects
- Edition effects
- On-scored Joker effects

### Red Seal + Steel + Baron + Mime Example

Let:
- $N_{Baron}$ = number of Baron Jokers (including Blueprint copies)
- $N_{Mime}$ = number of Mime Jokers
- A single Red Seal Steel King held in hand

Total multiplier contribution from this card:
$$M_{card} = (1.5_{Steel} \times 1.5_{Baron}^{N_{Baron}})^{1 + 1_{RedSeal} + N_{Mime}}$$

With 1 Baron, 1 Mime: $M_{card} = (1.5 \times 1.5)^{1+1+1} = 2.25^3 = 11.39$

With 2 Barons (via Blueprint), 1 Mime: $M_{card} = (1.5 \times 1.5^2)^3 = 3.375^3 = 38.44$

### Plasma Deck Modification

$$\text{Total Score} = \left(\frac{\text{Chips} + \text{Mult}}{2}\right)^2$$

---

## APPENDIX B: TESTING STRATEGY

### Unit Test Requirements

Every module must have >90% line coverage. Critical modules (scoring.py, hand_evaluator.py, jokers.py) must have >98% coverage.

### Integration Test Requirements

- A full run from initialization to Ante 8 victory must complete without errors
- Two runs with identical seeds must produce identical game state histories
- The Gymnasium environment must pass `gymnasium.utils.env_checker.check_env()`

### Regression Tests

After any change to the scoring engine or Joker implementations, run the full scoring test suite. Any test failure is a blocking issue.

---

## APPENDIX C: DEVELOPMENT GUIDELINES FOR CURSOR

1. **Always read this document before starting work on any phase.**
2. **Never skip ahead.** Complete each phase fully before starting the next.
3. **Run tests after every file change.** If tests fail, fix them before writing new code.
4. **Use type hints everywhere.** The `mypy --strict` check must pass.
5. **Write docstrings for every class and public method.**
6. **Keep functions small.** No function should exceed 50 lines. Extract helpers.
7. **No global mutable state.** Everything flows through GameState and EventBus.
8. **Log decisions, not just results.** The agent's reasoning must be traceable.
9. **When implementing Jokers, verify against the Balatro Wiki.** Do not guess at mechanics.
10. **When in doubt about game mechanics, search the web.** Accuracy is non-negotiable.
