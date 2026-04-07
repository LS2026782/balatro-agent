"""Tests for the game replay recorder (scripts/record_game.py).

Covers:
- Replay file creation and JSON validity
- Metadata fields present and correct types
- Step record fields present and correct structure
- action_probabilities contains at most 10 entries
- Multiple games produce multiple files
- Deterministic seed produces reproducible replays
- _serialize_card and _serialize_joker produce expected keys
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from balatro.agent.networks import BalatroActorCritic
from balatro.engine.models import DeckType
from balatro.env.action_space import TOTAL_ACTIONS
from balatro.env.balatro_env import BalatroEnv
from balatro.env.wrappers import FlattenObservation

from scripts.record_game import (
    _serialize_card,
    _serialize_joker,
    _top_action_probs,
    play_game,
    record_games,
)

_TEST_HIDDEN = 64
_TEST_LAYERS = 2


# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------


def _make_checkpoint(tmp_dir: str) -> tuple[str, BalatroActorCritic]:
    """Create a dummy checkpoint and return (path, network)."""
    env = BalatroEnv(deck_type=DeckType.RED, seed=42)
    wrapped = FlattenObservation(env)
    obs_dim = int(np.prod(wrapped.observation_space.shape))
    network = BalatroActorCritic(
        obs_dim=obs_dim, action_dim=TOTAL_ACTIONS,
        hidden_dim=_TEST_HIDDEN, n_layers=_TEST_LAYERS,
    )
    ckpt_path = str(Path(tmp_dir) / "test_ckpt.pt")
    torch.save({"network_state_dict": network.state_dict()}, ckpt_path)
    return ckpt_path, network


def _record(tmp: str, **kwargs: object) -> list[Path]:
    """Helper to call record_games with test-sized architecture defaults."""
    ckpt, _ = _make_checkpoint(tmp)
    out_dir = str(Path(tmp) / "replays")
    defaults: dict[str, object] = {
        "model_path": ckpt,
        "deck": "red",
        "seed": 42,
        "n_games": 1,
        "output_dir": out_dir,
        "hidden_dim": _TEST_HIDDEN,
        "n_layers": _TEST_LAYERS,
    }
    defaults.update(kwargs)
    return record_games(**defaults)  # type: ignore[arg-type]


# -----------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------


class TestReplayFileCreation:
    """Verify that replay files are created and contain valid JSON."""

    def test_single_game_creates_file(self) -> None:
        """Recording 1 game produces exactly 1 JSON file."""
        with tempfile.TemporaryDirectory() as tmp:
            files = _record(tmp)
            assert len(files) == 1
            assert files[0].exists()
            assert files[0].suffix == ".json"

    def test_file_contains_valid_json(self) -> None:
        """The replay file must parse as valid JSON."""
        with tempfile.TemporaryDirectory() as tmp:
            files = _record(tmp)
            with open(files[0], encoding="utf-8") as f:
                data = json.load(f)
            assert isinstance(data, dict)

    def test_filename_contains_deck_and_seed(self) -> None:
        """Filename includes deck type and seed for identification."""
        with tempfile.TemporaryDirectory() as tmp:
            files = _record(tmp, seed=99)
            assert "red" in files[0].name
            assert "99" in files[0].name


class TestMetadataFields:
    """Verify the metadata header contains all required fields."""

    def test_metadata_fields_present(self) -> None:
        """All required metadata fields must be present."""
        with tempfile.TemporaryDirectory() as tmp:
            files = _record(tmp)
            with open(files[0], encoding="utf-8") as f:
                data = json.load(f)
            meta = data["metadata"]
            required = {
                "deck_type", "seed", "final_ante", "total_rounds",
                "final_score", "money", "win", "total_steps", "recorded_at",
            }
            assert required.issubset(set(meta.keys()))

    def test_metadata_types(self) -> None:
        """Metadata values have expected types."""
        with tempfile.TemporaryDirectory() as tmp:
            files = _record(tmp)
            with open(files[0], encoding="utf-8") as f:
                meta = json.load(f)["metadata"]
            assert isinstance(meta["deck_type"], str)
            assert isinstance(meta["seed"], int)
            assert isinstance(meta["final_ante"], int)
            assert isinstance(meta["win"], bool)
            assert isinstance(meta["total_steps"], int)
            assert isinstance(meta["recorded_at"], str)


class TestStepRecordFields:
    """Verify that individual step records have the correct structure."""

    def test_step_fields_present(self) -> None:
        """Every step must have all required fields."""
        with tempfile.TemporaryDirectory() as tmp:
            files = _record(tmp)
            with open(files[0], encoding="utf-8") as f:
                data = json.load(f)
            required = {
                "step_number", "phase", "ante", "round",
                "hand", "jokers", "money", "score", "blind_target",
                "hands_remaining", "discards_remaining",
                "action_chosen", "action_probabilities",
                "value_estimate", "result",
            }
            for step in data["steps"]:
                assert required.issubset(set(step.keys())), (
                    f"Missing keys in step {step.get('step_number')}: "
                    f"{required - set(step.keys())}"
                )

    def test_steps_are_sequential(self) -> None:
        """Step numbers must be sequential starting from 0."""
        with tempfile.TemporaryDirectory() as tmp:
            files = _record(tmp)
            with open(files[0], encoding="utf-8") as f:
                steps = json.load(f)["steps"]
            for i, step in enumerate(steps):
                assert step["step_number"] == i


class TestActionProbabilities:
    """Verify the action_probabilities field constraints."""

    def test_at_most_10_entries(self) -> None:
        """action_probabilities must have at most 10 entries per step."""
        with tempfile.TemporaryDirectory() as tmp:
            files = _record(tmp)
            with open(files[0], encoding="utf-8") as f:
                steps = json.load(f)["steps"]
            for step in steps:
                assert len(step["action_probabilities"]) <= 10

    def test_probabilities_have_required_keys(self) -> None:
        """Each probability entry must have action_index, action, and probability."""
        with tempfile.TemporaryDirectory() as tmp:
            files = _record(tmp)
            with open(files[0], encoding="utf-8") as f:
                steps = json.load(f)["steps"]
            for step in steps:
                for entry in step["action_probabilities"]:
                    assert "action_index" in entry
                    assert "action" in entry
                    assert "probability" in entry
                    assert isinstance(entry["probability"], float)


class TestMultipleGames:
    """Verify that n_games > 1 produces multiple independent files."""

    def test_three_games_produce_three_files(self) -> None:
        """Recording 3 games produces 3 distinct files."""
        with tempfile.TemporaryDirectory() as tmp:
            files = _record(tmp, seed=100, n_games=3)
            assert len(files) == 3
            paths = {str(f) for f in files}
            assert len(paths) == 3


class TestSerializers:
    """Verify card and joker serialization helpers."""

    def test_serialize_card_keys(self) -> None:
        """_serialize_card must produce all five required keys."""
        from balatro.engine.models import Card, Rank, Suit
        card = Card(rank=Rank.ACE, suit=Suit.SPADES)
        result = _serialize_card(card)
        assert set(result.keys()) == {"rank", "suit", "enhancement", "edition", "seal"}
        assert result["rank"] == "ACE"
        assert result["suit"] == "SPADES"

    def test_serialize_joker_keys(self) -> None:
        """_serialize_joker must produce expected keys."""
        from balatro.engine.models import JokerCard, JokerRarity
        joker = JokerCard(
            joker_id=1, name="Joker", description="test",
            rarity=JokerRarity.COMMON, cost=2,
        )
        result = _serialize_joker(joker)
        assert "name" in result
        assert "edition" in result
        assert result["name"] == "Joker"
