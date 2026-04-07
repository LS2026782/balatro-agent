# Balatro Agent

Superhuman Balatro AI agent using hierarchical reinforcement learning with PPO, a complete headless game engine reimplementation, computer vision pipeline for live play, and interpretability tools for decision analysis.

## Features

- **Complete Game Engine** — Headless reimplementation of Balatro's core mechanics: 13 hand types, 150 Jokers, 55 consumables, 32 vouchers, 21 tags, 25 boss blinds, 15 deck types, and a fully deterministic scoring pipeline.
- **Gymnasium Environment** — Standard RL interface with structured observation space, 496-action discrete action space, action masking, and potential-based reward shaping.
- **Hierarchical RL Agent** — Shared-backbone actor-critic network with separate Tactical Agent (HAND phase: play/discard) and Strategic Agent (BLIND_SELECT, SHOP, PACK_OPEN phases), trained via PPO with GAE.
- **Computer Vision Pipeline** — Screen capture, YOLO object detection, PaddleOCR text extraction, and template matching for live game state parsing.
- **Knowledge Base** — Joker tier rankings, economy heuristics, deck-specific strategy profiles, hand scaling curves, and meta-strategy archetypes.
- **Evaluation Framework** — Seeded benchmarks across all 15 decks, best-of-five matches, aggregate statistics with confidence intervals, and SHAP/LIME interpretability.

## Installation

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
# Clone the repository
git clone https://github.com/your-username/balatro-agent.git
cd balatro-agent

# Create virtual environment and install dependencies
uv venv
uv sync
uv sync --extra dev

# Install PyTorch (CPU)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Optional: install interpretability packages
pip install shap lime
```

## Running Tests

```bash
# Run the full test suite
uv run pytest

# Run with verbose output
uv run pytest -v

# Run a specific phase's tests
uv run pytest tests/engine/test_models.py
uv run pytest tests/agent/test_agent.py
uv run pytest tests/integration/test_full_run.py
```

## Quickstart: Training

Train the agent using PPO on the simulated Balatro engine:

```bash
python scripts/train.py \
    --deck red \
    --total-timesteps 10000000 \
    --seed 42 \
    --lr 3e-4 \
    --hidden-dim 512 \
    --n-steps 2048 \
    --checkpoint-dir checkpoints \
    --checkpoint-interval 50
```

Key arguments:
- `--deck` — Starting deck type (red, blue, yellow, green, black, magic, nebula, ghost, abandoned, checkered, anaglyph, painted, plasma, erratic, zodiac)
- `--total-timesteps` — Total environment steps for training
- `--checkpoint-dir` — Directory for saving model checkpoints
- `--checkpoint-interval` — Save a checkpoint every N PPO iterations

## Quickstart: Evaluation

Benchmark the agent across deck types with seeded runs:

```bash
# Evaluate with random agent (no trained model)
python scripts/evaluate.py --n-seeds 10

# Evaluate a trained model on specific decks
python scripts/evaluate.py \
    --model-path checkpoints/checkpoint_final.pt \
    --decks red blue yellow \
    --n-seeds 50

# Export results as JSON
python scripts/evaluate.py \
    --n-seeds 100 \
    --output-format json \
    --output-file results.json
```

## Quickstart: Live Play

Run the trained agent against the live Balatro game (requires the game to be running):

```bash
python scripts/play_live.py \
    --model-path checkpoints/checkpoint_final.pt \
    --fps 2
```

The agent will:
1. Capture the game window via screen capture
2. Parse the game state using computer vision
3. Recommend actions with confidence scores
4. Display top contributing factors for each decision

## Quickstart: Vision Data Collection

Collect screenshots for training the YOLO object detection model:

```bash
python scripts/collect_vision_data.py \
    --duration 300 \
    --interval 2.0 \
    --output-dir vision_data/screenshots
```

## Project Structure

```
balatro-agent/
├── src/balatro/
│   ├── engine/          # Headless game reimplementation
│   │   ├── models.py        # Core data models and enumerations
│   │   ├── constants.py     # Base game constants and mappings
│   │   ├── events.py        # Synchronous event bus
│   │   ├── state.py         # Game state management and transitions
│   │   ├── game_loop.py     # Run orchestration and Gymnasium interface
│   │   ├── hand_evaluator.py # Poker hand identification (13 types)
│   │   ├── scoring.py       # 6-stage scoring activation sequence
│   │   ├── jokers.py        # 150 Joker handler implementations
│   │   ├── joker_registry.py # Decorator-based Joker registration
│   │   ├── consumables.py   # Tarot, Planet, Spectral card effects
│   │   ├── vouchers.py      # Permanent run modifiers
│   │   ├── tags.py          # Tag effects (immediate and shop-trigger)
│   │   ├── shop.py          # Deterministic shop generation
│   │   ├── economy.py       # Economy management (payouts, interest)
│   │   ├── boss_blinds.py   # 25 Boss Blind effect handlers
│   │   ├── deck.py          # 15 deck type definitions and modifiers
│   │   └── rng.py           # Seeded PRNG with fork() for subsystems
│   ├── env/             # Gymnasium environment wrapper
│   │   ├── observation.py   # Observation encoding (multi-hot, normalized)
│   │   ├── action_space.py  # 496-action discrete space with masking
│   │   ├── reward.py        # Potential-based reward shaping
│   │   ├── balatro_env.py   # Main BalatroEnv class
│   │   └── wrappers.py      # FlattenObservation wrapper
│   ├── vision/          # Computer vision pipeline
│   │   ├── capture.py       # Screen capture (mss)
│   │   ├── regions.py       # Screen region definitions
│   │   ├── detector.py      # YOLO object detection wrapper
│   │   ├── ocr.py           # PaddleOCR text extraction
│   │   ├── template_matcher.py # OpenCV template matching
│   │   └── state_parser.py  # Vision → observation tensor
│   ├── agent/           # RL agent architecture
│   │   ├── networks.py      # BalatroActorCritic (shared backbone + heads)
│   │   ├── buffers.py       # RolloutBuffer with GAE
│   │   ├── ppo.py           # PPO-Clip implementation
│   │   ├── tactical_agent.py # HAND phase action selection
│   │   ├── strategic_agent.py # BLIND_SELECT/SHOP/PACK_OPEN selection
│   │   └── trainer.py       # Training orchestration + checkpointing
│   ├── knowledge/       # Heuristic priors and meta-knowledge
│   │   ├── joker_tiers.py   # Tier rankings for all 150 Jokers
│   │   ├── economy_rules.py # Economy benchmarks and heuristics
│   │   ├── deck_profiles.py # Strategic profiles for 15 decks
│   │   ├── hand_scaling.py  # Hand value scaling curves
│   │   └── meta_strategies.py # Build archetype definitions
│   └── evaluation/      # Evaluation and interpretability
│       ├── metrics.py       # RunResult, MatchResult, AggregateStats
│       ├── benchmark.py     # BenchmarkRunner (full, best-of-five)
│       ├── interpretability.py # SHAP and LIME explanations
│       └── visualizer.py    # Text-based decision visualization
├── tests/               # Test suites (850+ tests)
│   ├── engine/              # Engine unit tests
│   ├── env/                 # Environment tests
│   ├── vision/              # Vision pipeline tests
│   ├── agent/               # Agent architecture tests
│   ├── knowledge/           # Knowledge base tests
│   ├── evaluation/          # Evaluation framework tests
│   └── integration/         # End-to-end integration tests
├── scripts/             # CLI entrypoints
│   ├── train.py             # Training launcher
│   ├── evaluate.py          # Benchmark runner
│   ├── play_live.py         # Live game integration
│   └── collect_vision_data.py # Screenshot collection
├── data/
│   └── joker_data.json      # Metadata for all 150 Jokers
└── pyproject.toml           # Project configuration
```

## Architecture

### Game Engine

The engine is a complete headless reimplementation of Balatro's core mechanics. All game state flows through a single `GameState` Pydantic model, managed by `GameStateManager` which enforces legal state transitions. The `GameLoop` orchestrates a full run from initialization to completion.

### Scoring Pipeline

The scoring engine implements the exact 6-stage activation sequence from Balatro:
1. Base hand chips and mult from hand type and level
2. Enhancement effects on played cards (with retriggers)
3. Edition effects on played cards
4. Joker on-scored effects per card
5. Held-in-hand card effects
6. Independent Joker effects and consumable bonuses

### RL Agent

The agent uses a shared-backbone `BalatroActorCritic` network (4 layers, 512 hidden, LayerNorm + ReLU + Dropout) with separate policy and value heads. Two wrapper agents handle different game phases:

- **TacticalAgent** — HAND phase only (play/discard card combinations)
- **StrategicAgent** — BLIND_SELECT, SHOP, PACK_OPEN phases

Training uses PPO-Clip with GAE (lambda=0.95), entropy bonus, gradient clipping, and cosine LR annealing.

### Determinism

Full reproducibility is guaranteed through `SeededRNG` with `fork()` method creating isolated random sequences for each subsystem (deck shuffle, shop generation, pack contents, boss selection, Lucky/Glass card checks). Two runs with identical seeds produce byte-identical game states.
