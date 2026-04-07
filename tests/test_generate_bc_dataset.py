"""Tests for the behavioral-cloning dataset generator (Phase 2B)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from balatro.engine.models import DeckType
from balatro.env.action_space import TOTAL_ACTIONS
from balatro.env.balatro_env import BalatroEnv
from balatro.env.wrappers import FlattenObservation
from scripts.generate_bc_dataset import generate_dataset

# Pre-compute the expected obs_dim once.
_env = BalatroEnv(deck_type=DeckType.RED, seed=0)
_wrapped = FlattenObservation(_env)
_OBS_DIM = int(np.prod(_wrapped.observation_space.shape))


def _generate(
    n_games: int = 3,
    seed: int = 42,
    out_path: str | None = None,
) -> Path:
    """Run the generator and return the output path."""
    if out_path is None:
        out_path = str(
            Path(tempfile.mkdtemp()) / "test_bc.npz",
        )
    return generate_dataset(
        n_games=n_games,
        deck="red",
        seed=seed,
        output=out_path,
        print_progress=False,
    )


def _load(path: Path) -> dict[str, np.ndarray]:
    """Load an .npz and return a plain dict (closes the file handle)."""
    with np.load(str(path)) as f:
        return {k: f[k] for k in f.files}


class TestDatasetCreation:
    """Basic file creation and validity."""

    def test_produces_npz_file(self, tmp_path: Path) -> None:
        path = _generate(n_games=3, out_path=str(tmp_path / "bc.npz"))
        assert path.exists()
        assert path.suffix == ".npz"

    def test_contains_all_keys(self, tmp_path: Path) -> None:
        path = _generate(n_games=3, out_path=str(tmp_path / "bc.npz"))
        data = _load(path)
        assert set(data.keys()) == {
            "observations", "card_masks", "modes", "action_masks",
        }

    def test_nonempty_dataset(self, tmp_path: Path) -> None:
        path = _generate(n_games=3, out_path=str(tmp_path / "bc.npz"))
        data = _load(path)
        assert data["observations"].shape[0] > 0


class TestObservations:
    """Validate the observations array."""

    def test_shape(self, tmp_path: Path) -> None:
        path = _generate(n_games=3, out_path=str(tmp_path / "bc.npz"))
        obs = _load(path)["observations"]
        assert obs.ndim == 2
        assert obs.shape[1] == _OBS_DIM

    def test_dtype(self, tmp_path: Path) -> None:
        path = _generate(n_games=3, out_path=str(tmp_path / "bc.npz"))
        obs = _load(path)["observations"]
        assert obs.dtype == np.float32


class TestCardMasks:
    """Validate the card_masks array."""

    def test_shape(self, tmp_path: Path) -> None:
        path = _generate(n_games=3, out_path=str(tmp_path / "bc.npz"))
        cm = _load(path)["card_masks"]
        assert cm.ndim == 2
        assert cm.shape[1] == 8

    def test_values_binary(self, tmp_path: Path) -> None:
        path = _generate(n_games=3, out_path=str(tmp_path / "bc.npz"))
        cm = _load(path)["card_masks"]
        unique = set(np.unique(cm).tolist())
        assert unique.issubset({0.0, 1.0})

    def test_selection_count(self, tmp_path: Path) -> None:
        """Each card_mask should have between 1 and 5 cards selected."""
        path = _generate(n_games=3, out_path=str(tmp_path / "bc.npz"))
        cm = _load(path)["card_masks"]
        sums = cm.sum(axis=1)
        assert np.all(sums >= 1)
        assert np.all(sums <= 5)


class TestModes:
    """Validate the modes array."""

    def test_shape(self, tmp_path: Path) -> None:
        path = _generate(n_games=3, out_path=str(tmp_path / "bc.npz"))
        data = _load(path)
        assert data["modes"].shape == (data["observations"].shape[0],)

    def test_values(self, tmp_path: Path) -> None:
        """Modes should be 0 (play) or 1 (discard)."""
        path = _generate(n_games=3, out_path=str(tmp_path / "bc.npz"))
        modes = _load(path)["modes"]
        assert set(np.unique(modes).tolist()).issubset({0, 1})


class TestActionMasks:
    """Validate the action_masks array."""

    def test_shape(self, tmp_path: Path) -> None:
        path = _generate(n_games=3, out_path=str(tmp_path / "bc.npz"))
        data = _load(path)
        assert data["action_masks"].shape == (
            data["observations"].shape[0], TOTAL_ACTIONS,
        )


class TestSeedVariety:
    """Different seeds should produce different observations."""

    def test_different_seeds_different_obs(self, tmp_path: Path) -> None:
        p1 = _generate(
            n_games=3, seed=42,
            out_path=str(tmp_path / "a.npz"),
        )
        p2 = _generate(
            n_games=3, seed=9999,
            out_path=str(tmp_path / "b.npz"),
        )
        o1 = _load(p1)["observations"]
        o2 = _load(p2)["observations"]
        n = min(len(o1), len(o2))
        assert not np.array_equal(o1[:n], o2[:n])
