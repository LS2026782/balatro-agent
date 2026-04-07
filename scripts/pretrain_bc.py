"""Pre-train the tactical heads via supervised behavioural cloning.

Loads a ``.npz`` dataset produced by ``generate_bc_dataset.py`` and
trains the card-selection head (8-way binary) and play/discard mode
head (2-way categorical) to reproduce the heuristic agent's decisions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from balatro.agent.networks import BalatroActorCritic


def load_dataset(
    path: str,
    val_frac: float = 0.1,
) -> tuple[TensorDataset, TensorDataset]:
    """Load ``.npz`` and return (train, val) ``TensorDataset`` pairs."""
    with np.load(path) as f:
        obs = torch.from_numpy(f["observations"])
        card_masks = torch.from_numpy(f["card_masks"])
        modes = torch.from_numpy(f["modes"])

    n = len(obs)
    n_val = max(1, int(n * val_frac))
    n_train = n - n_val

    idx = torch.randperm(n)
    train_idx, val_idx = idx[:n_train], idx[n_train:]

    train_ds = TensorDataset(
        obs[train_idx], card_masks[train_idx], modes[train_idx],
    )
    val_ds = TensorDataset(
        obs[val_idx], card_masks[val_idx], modes[val_idx],
    )
    return train_ds, val_ds


def _compute_val_metrics(
    network: BalatroActorCritic,
    val_ds: TensorDataset,
    batch_size: int,
) -> tuple[float, float, float]:
    """Return (card_acc, mode_acc, exact_match_acc) on the val set."""
    network.eval()
    loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    card_correct = 0
    card_total = 0
    mode_correct = 0
    exact_correct = 0
    n_total = 0

    with torch.no_grad():
        for obs_b, cm_b, mode_b in loader:
            card_logits, mode_logits, _ = network.forward_factored_tactical(obs_b)

            pred_cards = (card_logits > 0.0).float()
            card_correct += (pred_cards == cm_b).sum().item()
            card_total += cm_b.numel()

            pred_mode = mode_logits.argmax(dim=-1)
            mode_correct += (pred_mode == mode_b).sum().item()

            cards_match = (pred_cards == cm_b).all(dim=-1)
            mode_match = pred_mode == mode_b
            exact_correct += (cards_match & mode_match).sum().item()
            n_total += len(obs_b)

    card_acc = card_correct / max(card_total, 1)
    mode_acc = mode_correct / max(n_total, 1)
    exact_acc = exact_correct / max(n_total, 1)
    return card_acc, mode_acc, exact_acc


def train(
    dataset_path: str,
    output_path: str,
    epochs: int = 50,
    batch_size: int = 256,
    lr: float = 1e-3,
    hidden_dim: int = 512,
    n_layers: int = 4,
    shared_backbone: bool = True,
    early_stop_threshold: float = 0.85,
    *,
    print_progress: bool = True,
) -> tuple[BalatroActorCritic, list[dict[str, float]]]:
    """Run BC pre-training and save the checkpoint.

    Returns the trained network and a list of per-epoch metric dicts.
    """
    train_ds, val_ds = load_dataset(dataset_path)

    obs_dim = int(train_ds.tensors[0].shape[1])
    network = BalatroActorCritic(
        obs_dim=obs_dim,
        action_dim=496,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        shared_backbone=shared_backbone,
    )

    optimizer = torch.optim.Adam(network.parameters(), lr=lr)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        network.train()
        epoch_loss = 0.0
        n_batches = 0

        for obs_b, cm_b, mode_b in train_loader:
            card_logits, mode_logits, _ = network.forward_factored_tactical(obs_b)

            card_loss = F.binary_cross_entropy_with_logits(card_logits, cm_b)
            mode_loss = F.cross_entropy(mode_logits, mode_b)
            loss = card_loss + mode_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        card_acc, mode_acc, exact_acc = _compute_val_metrics(
            network, val_ds, batch_size,
        )

        record = {
            "epoch": float(epoch),
            "train_loss": avg_loss,
            "val_card_acc": card_acc,
            "val_mode_acc": mode_acc,
            "val_exact_match": exact_acc,
        }
        history.append(record)

        if print_progress:
            print(
                f"Epoch {epoch:3d} | loss {avg_loss:.4f} | "
                f"card {card_acc:.3f} | mode {mode_acc:.3f} | "
                f"exact {exact_acc:.3f}",
            )

        if exact_acc >= early_stop_threshold:
            if print_progress:
                print(
                    f"Early stopping — exact-match accuracy "
                    f"{exact_acc:.3f} >= {early_stop_threshold}",
                )
            break

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(network.state_dict(), str(out))
    if print_progress:
        print(f"Checkpoint saved to {out}")

    return network, history


def main() -> None:
    """Parse CLI arguments and run pre-training."""
    parser = argparse.ArgumentParser(
        description="Pre-train tactical heads via behavioral cloning",
    )
    parser.add_argument(
        "--dataset", type=str, default="data/bc_dataset.npz",
        help="Path to the BC .npz dataset (default: data/bc_dataset.npz)",
    )
    parser.add_argument(
        "--output", type=str, default="checkpoints/bc_pretrained.pt",
        help="Output checkpoint path (default: checkpoints/bc_pretrained.pt)",
    )
    parser.add_argument(
        "--epochs", type=int, default=50,
        help="Maximum training epochs (default: 50)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=256,
        help="Minibatch size (default: 256)",
    )
    parser.add_argument(
        "--lr", type=float, default=1e-3,
        help="Learning rate (default: 1e-3)",
    )
    parser.add_argument(
        "--hidden-dim", type=int, default=512,
        help="Network hidden dimension (default: 512)",
    )
    parser.add_argument(
        "--n-layers", type=int, default=4,
        help="Backbone depth (default: 4)",
    )
    parser.add_argument(
        "--shared-backbone", action=argparse.BooleanOptionalAction,
        default=True,
        help="Use shared backbone (default: shared)",
    )
    args = parser.parse_args()

    train(
        dataset_path=args.dataset,
        output_path=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
        shared_backbone=args.shared_backbone,
    )


if __name__ == "__main__":
    main()
