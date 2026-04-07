"""Behavioral cloning trainer — learn to imitate human Balatro play.

Trains the ``BalatroActorCritic`` policy to reproduce human actions
via supervised cross-entropy loss, optionally filtering by game phase
or run outcome.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split

from balatro.agent.networks import BalatroActorCritic
from balatro.imitation.demo_database import DemoDatabase


class DemoDataset(Dataset):
    """PyTorch dataset wrapping demonstration data."""

    def __init__(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        masks: np.ndarray,
    ) -> None:
        self.observations = torch.tensor(observations, dtype=torch.float32)
        self.actions = torch.tensor(actions, dtype=torch.long)
        self.masks = torch.tensor(masks, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.actions)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        return self.observations[idx], self.actions[idx], self.masks[idx]


class BCTrainer:
    """Train a policy network to imitate human demonstrations."""

    def __init__(
        self,
        network: BalatroActorCritic,
        db: DemoDatabase,
        lr: float = 1e-3,
        batch_size: int = 64,
        val_split: float = 0.1,
        device: str = "cpu",
    ) -> None:
        self.network = network.to(device)
        self.db = db
        self.lr = lr
        self.batch_size = batch_size
        self.val_split = val_split
        self.device = device
        self.optimizer = torch.optim.Adam(network.parameters(), lr=lr)

    def prepare_data(
        self,
        phase_filter: Optional[str] = None,
        wins_only: bool = False,
    ) -> tuple[DataLoader, DataLoader]:
        """Load demonstrations and create train/val dataloaders."""
        print("Loading demonstrations from database...")
        observations, actions, masks = self.db.get_training_data(
            phase_filter=phase_filter,
            wins_only=wins_only,
        )

        print(f"Loaded {len(actions)} demonstrations")
        print(f"  Observation shape: {observations.shape}")
        print(f"  Unique actions: {len(np.unique(actions))}")

        valid_mask = actions >= 0
        observations = observations[valid_mask]
        actions = actions[valid_mask]
        masks = masks[valid_mask]
        print(f"  Valid transitions (action >= 0): {len(actions)}")

        dataset = DemoDataset(observations, actions, masks)

        val_size = max(int(len(dataset) * self.val_split), 1)
        train_size = len(dataset) - val_size
        train_ds, val_ds = random_split(dataset, [train_size, val_size])

        train_loader = DataLoader(
            train_ds, batch_size=self.batch_size,
            shuffle=True, drop_last=len(train_ds) > self.batch_size,
        )
        val_loader = DataLoader(
            val_ds, batch_size=self.batch_size, shuffle=False,
        )

        print(f"  Train: {train_size}, Val: {val_size}")
        return train_loader, val_loader

    def train(
        self,
        epochs: int = 50,
        phase_filter: Optional[str] = None,
        wins_only: bool = False,
        checkpoint_path: Optional[str] = None,
    ) -> dict[str, list[float]]:
        """Run behavioral cloning training. Returns loss/accuracy history."""
        train_loader, val_loader = self.prepare_data(phase_filter, wins_only)

        best_val_acc = 0.0
        history: dict[str, list[float]] = {
            "train_loss": [], "train_acc": [],
            "val_loss": [], "val_acc": [],
        }

        for epoch in range(1, epochs + 1):
            train_loss, train_acc = self._train_epoch(train_loader)
            val_loss, val_acc = self._eval_epoch(val_loader)

            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            print(
                f"Epoch {epoch:3d}/{epochs}  "
                f"train_loss={train_loss:.4f}  train_acc={train_acc:.3f}  "
                f"val_loss={val_loss:.4f}  val_acc={val_acc:.3f}",
            )

            if val_acc >= best_val_acc:
                best_val_acc = val_acc
                if checkpoint_path:
                    torch.save(
                        {
                            "model_state_dict": self.network.state_dict(),
                            "optimizer_state_dict": self.optimizer.state_dict(),
                            "epoch": epoch,
                            "val_acc": val_acc,
                            "training_type": "behavioral_cloning",
                        },
                        checkpoint_path,
                    )
                    print(f"  -> Saved best model (val_acc={val_acc:.3f})")

        print(f"\nTraining complete. Best val accuracy: {best_val_acc:.3f}")
        return history

    def _train_epoch(
        self, loader: DataLoader,
    ) -> tuple[float, float]:
        """Run a single training epoch. Returns (loss, accuracy)."""
        self.network.train()
        loss_sum = 0.0
        correct = 0
        total = 0

        for obs, actions, masks in loader:
            obs = obs.to(self.device)
            actions = actions.to(self.device)
            masks = masks.to(self.device)

            logits, _ = self.network(obs, action_mask=masks)
            loss = F.cross_entropy(logits, actions)

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
            self.optimizer.step()

            loss_sum += loss.item() * len(actions)
            correct += (logits.argmax(dim=-1) == actions).sum().item()
            total += len(actions)

        return loss_sum / max(total, 1), correct / max(total, 1)

    def _eval_epoch(
        self, loader: DataLoader,
    ) -> tuple[float, float]:
        """Run a single validation epoch. Returns (loss, accuracy)."""
        self.network.eval()
        loss_sum = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for obs, actions, masks in loader:
                obs = obs.to(self.device)
                actions = actions.to(self.device)
                masks = masks.to(self.device)

                logits, _ = self.network(obs, action_mask=masks)
                loss = F.cross_entropy(logits, actions)

                loss_sum += loss.item() * len(actions)
                correct += (logits.argmax(dim=-1) == actions).sum().item()
                total += len(actions)

        return loss_sum / max(total, 1), correct / max(total, 1)
