"""Train the agent via behavioral cloning from recorded demonstrations.

Usage:
    python scripts/train_bc.py --epochs 100 --checkpoint checkpoints/bc_model.pt
    python scripts/train_bc.py --wins-only --phase hand
"""

from __future__ import annotations

import argparse
import os

import torch

from balatro.agent.networks import BalatroActorCritic
from balatro.imitation.bc_trainer import BCTrainer
from balatro.imitation.demo_database import DemoDatabase


def main() -> None:
    """CLI entrypoint for behavioral cloning training."""
    parser = argparse.ArgumentParser(
        description="Behavioral cloning training",
    )
    parser.add_argument(
        "--db", type=str, default="data/demonstrations.db",
        help="Demonstration database path",
    )
    parser.add_argument(
        "--epochs", type=int, default=50,
        help="Training epochs",
    )
    parser.add_argument(
        "--lr", type=float, default=1e-3,
        help="Learning rate",
    )
    parser.add_argument(
        "--batch-size", type=int, default=64,
        help="Batch size",
    )
    parser.add_argument(
        "--phase", type=str, default=None,
        help="Filter by game phase (hand, shop, blind_select)",
    )
    parser.add_argument(
        "--wins-only", action="store_true",
        help="Only train on winning runs",
    )
    parser.add_argument(
        "--checkpoint", type=str,
        default="checkpoints/bc_model.pt",
        help="Output checkpoint path",
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Resume from existing checkpoint",
    )
    parser.add_argument(
        "--obs-dim", type=int, default=1574,
        help="Observation dimension (must match env)",
    )
    parser.add_argument(
        "--hidden-dim", type=int, default=512,
        help="Network hidden dimension",
    )
    args = parser.parse_args()

    db = DemoDatabase(args.db)
    stats = db.get_stats()
    print(
        f"Database: {stats['total_transitions']} transitions, "
        f"{stats['total_runs']} runs, "
        f"{stats['win_rate']:.1%} win rate",
    )

    if stats["total_transitions"] == 0:
        print("No demonstrations found. Record some gameplay first:")
        print("  python scripts/record_demos.py --deck red")
        return

    network = BalatroActorCritic(
        obs_dim=args.obs_dim,
        action_dim=496,
        hidden_dim=args.hidden_dim,
    )

    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        network.load_state_dict(checkpoint["model_state_dict"])
        print(f"Resumed from {args.resume}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on: {device}")

    os.makedirs(os.path.dirname(args.checkpoint), exist_ok=True)

    trainer = BCTrainer(
        network=network,
        db=db,
        lr=args.lr,
        batch_size=args.batch_size,
        device=device,
    )

    trainer.train(
        epochs=args.epochs,
        phase_filter=args.phase,
        wins_only=args.wins_only,
        checkpoint_path=args.checkpoint,
    )

    print(f"\nTo fine-tune with RL, run:")
    print(
        f"  python scripts/train.py --deck red --total-timesteps 5000000 "
        f"--resume {args.checkpoint}",
    )


if __name__ == "__main__":
    main()
