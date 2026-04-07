"""Tests for the behavioral-cloning pre-training script (Phase 2C)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import pytest

from balatro.agent.networks import BalatroActorCritic
from scripts.pretrain_bc import load_dataset, train


# ---------------------------------------------------------------------------
# Fixtures — small synthetic datasets
# ---------------------------------------------------------------------------

_OBS_DIM = 64


def _make_npz(
    path: Path,
    n: int = 200,
    obs_dim: int = _OBS_DIM,
    *,
    fixed_cards: list[int] | None = None,
    fixed_mode: int = 0,
) -> Path:
    """Create a tiny .npz dataset. Cards default to [0,1] play."""
    rng = np.random.default_rng(0)
    obs = rng.standard_normal((n, obs_dim)).astype(np.float32)

    card_masks = np.zeros((n, 8), dtype=np.float32)
    if fixed_cards is None:
        fixed_cards = [0, 1]
    for c in fixed_cards:
        card_masks[:, c] = 1.0

    modes = np.full(n, fixed_mode, dtype=np.int64)
    action_masks = np.ones((n, 496), dtype=np.float32)

    out = path / "bc_test.npz"
    np.savez_compressed(
        str(out),
        observations=obs,
        card_masks=card_masks,
        modes=modes,
        action_masks=action_masks,
    )
    return out


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestLoadDataset:
    """Loading and splitting the .npz file."""

    def test_loads_without_error(self, tmp_path: Path) -> None:
        npz = _make_npz(tmp_path)
        train_ds, val_ds = load_dataset(str(npz))
        assert len(train_ds) > 0
        assert len(val_ds) > 0

    def test_split_sizes(self, tmp_path: Path) -> None:
        npz = _make_npz(tmp_path, n=100)
        train_ds, val_ds = load_dataset(str(npz), val_frac=0.1)
        assert len(train_ds) == 90
        assert len(val_ds) == 10


class TestTrainStep:
    """One training step produces finite loss."""

    def test_one_step_finite_loss(self, tmp_path: Path) -> None:
        npz = _make_npz(tmp_path, n=50)
        _, history = train(
            dataset_path=str(npz),
            output_path=str(tmp_path / "ckpt.pt"),
            epochs=1,
            batch_size=32,
            lr=1e-3,
            hidden_dim=32,
            n_layers=2,
            print_progress=False,
        )
        assert len(history) == 1
        assert np.isfinite(history[0]["train_loss"])


class TestOutputShapes:
    """Network heads produce correct shapes."""

    def test_card_logits_shape(self) -> None:
        net = BalatroActorCritic(
            obs_dim=_OBS_DIM, action_dim=496,
            hidden_dim=32, n_layers=2,
        )
        obs = torch.randn(4, _OBS_DIM)
        cl, ml, v = net.forward_factored_tactical(obs)
        assert cl.shape == (4, 8)

    def test_mode_logits_shape(self) -> None:
        net = BalatroActorCritic(
            obs_dim=_OBS_DIM, action_dim=496,
            hidden_dim=32, n_layers=2,
        )
        obs = torch.randn(4, _OBS_DIM)
        cl, ml, v = net.forward_factored_tactical(obs)
        assert ml.shape == (4, 2)


class TestLearning:
    """After several epochs on a trivial pattern the network should learn it."""

    def test_card_accuracy_exceeds_90(self, tmp_path: Path) -> None:
        npz = _make_npz(tmp_path, n=500, fixed_cards=[0, 1], fixed_mode=0)
        _, history = train(
            dataset_path=str(npz),
            output_path=str(tmp_path / "ckpt.pt"),
            epochs=15,
            batch_size=64,
            lr=3e-3,
            hidden_dim=32,
            n_layers=2,
            print_progress=False,
            early_stop_threshold=1.01,
        )
        last = history[-1]
        assert last["val_card_acc"] > 0.90

    def test_mode_accuracy_exceeds_90(self, tmp_path: Path) -> None:
        npz = _make_npz(tmp_path, n=500, fixed_cards=[0, 1], fixed_mode=0)
        _, history = train(
            dataset_path=str(npz),
            output_path=str(tmp_path / "ckpt.pt"),
            epochs=15,
            batch_size=64,
            lr=3e-3,
            hidden_dim=32,
            n_layers=2,
            print_progress=False,
            early_stop_threshold=1.01,
        )
        last = history[-1]
        assert last["val_mode_acc"] > 0.90


class TestCheckpointSaveLoad:
    """Checkpoint persistence and reproducibility."""

    def test_checkpoint_saved(self, tmp_path: Path) -> None:
        npz = _make_npz(tmp_path, n=50)
        ckpt_path = tmp_path / "ckpt.pt"
        train(
            dataset_path=str(npz),
            output_path=str(ckpt_path),
            epochs=1,
            batch_size=32,
            lr=1e-3,
            hidden_dim=32,
            n_layers=2,
            print_progress=False,
        )
        assert ckpt_path.exists()

    def test_loaded_checkpoint_matches(self, tmp_path: Path) -> None:
        npz = _make_npz(tmp_path, n=50)
        ckpt_path = tmp_path / "ckpt.pt"
        original, _ = train(
            dataset_path=str(npz),
            output_path=str(ckpt_path),
            epochs=2,
            batch_size=32,
            lr=1e-3,
            hidden_dim=32,
            n_layers=2,
            print_progress=False,
        )

        loaded = BalatroActorCritic(
            obs_dim=_OBS_DIM, action_dim=496,
            hidden_dim=32, n_layers=2,
        )
        loaded.load_state_dict(torch.load(str(ckpt_path), weights_only=True))
        loaded.eval()
        original.eval()

        obs = torch.randn(8, _OBS_DIM)
        with torch.no_grad():
            cl1, ml1, v1 = original.forward_factored_tactical(obs)
            cl2, ml2, v2 = loaded.forward_factored_tactical(obs)
        assert torch.allclose(cl1, cl2)
        assert torch.allclose(ml1, ml2)
        assert torch.allclose(v1, v2)


class TestEarlyStopping:
    """Training terminates early when accuracy threshold is exceeded."""

    def test_early_stop_triggers(self, tmp_path: Path) -> None:
        npz = _make_npz(tmp_path, n=500, fixed_cards=[0, 1], fixed_mode=0)
        _, history = train(
            dataset_path=str(npz),
            output_path=str(tmp_path / "ckpt.pt"),
            epochs=100,
            batch_size=64,
            lr=3e-3,
            hidden_dim=32,
            n_layers=2,
            print_progress=False,
            early_stop_threshold=0.80,
        )
        assert len(history) < 100
        assert history[-1]["val_exact_match"] >= 0.80
