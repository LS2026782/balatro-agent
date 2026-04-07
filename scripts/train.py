"""Main training entrypoint for the Balatro RL agent."""

from __future__ import annotations

import argparse
import logging

import numpy as np
import torch

from balatro.agent.networks import BalatroActorCritic, TacticalQNetwork
from balatro.agent.strategic_agent import StrategicAgent
from balatro.agent.tactical_agent import TacticalAgent
from balatro.engine.models import DeckType
from balatro.env.balatro_env import BalatroEnv
from balatro.env.curriculum import CurriculumWrapper
from balatro.agent.trainer import TrainingOrchestrator

logger = logging.getLogger(__name__)


def main() -> None:
    """Parse arguments and launch training."""
    parser = argparse.ArgumentParser(description="Train the Balatro RL agent")
    parser.add_argument("--deck", type=str, default="red")
    parser.add_argument("--total-timesteps", type=int, default=10_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--n-steps", type=int, default=2048)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--checkpoint-interval", type=int, default=50)
    parser.add_argument("--entropy-coef", type=float, default=0.05)
    parser.add_argument(
        "--entropy-floor", type=float, default=0.001,
        help="Minimum entropy before coeff doubling (default: 0.001)",
    )
    parser.add_argument(
        "--shared-backbone",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use a single shared backbone (default). "
        "Pass --no-shared-backbone for independent tactical/strategic backbones.",
    )
    parser.add_argument(
        "--use-q-network",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use TacticalQNetwork for HAND-phase decisions (default). "
        "Pass --no-use-q-network for Bernoulli fallback.",
    )
    parser.add_argument(
        "--q-temperature", type=float, default=1.0,
        help="Softmax temperature for Q-value exploration (default: 1.0)",
    )
    parser.add_argument(
        "--use-scoring",
        action="store_true",
        default=False,
        help="Use deterministic scoring for HAND-phase decisions "
        "(mutually exclusive with --use-q-network)",
    )
    parser.add_argument("--log-level", type=str, default="INFO")
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Resume from a checkpoint (BC or previous RL)",
    )
    parser.add_argument(
        "--pretrained", type=str, default=None,
        help="Path to a BC-pretrained checkpoint for weight initialisation",
    )
    parser.add_argument(
        "--curriculum",
        action="store_true",
        default=False,
        help="Enable curriculum learning with progressive difficulty",
    )
    parser.add_argument(
        "--initial-difficulty", type=float, default=0.1,
        help="Starting difficulty when curriculum is enabled (default: 0.1)",
    )
    parser.add_argument(
        "--difficulty-increment", type=float, default=0.05,
        help="Difficulty step per threshold crossing (default: 0.05)",
    )
    parser.add_argument(
        "--difficulty-threshold", type=float, default=0.55,
        help="Win rate needed to increase difficulty (default: 0.55)",
    )
    args = parser.parse_args()

    if args.use_scoring and args.use_q_network:
        parser.error(
            "--use-scoring and --use-q-network are mutually exclusive. "
            "Pass --no-use-q-network when using --use-scoring.",
        )

    logging.basicConfig(level=getattr(logging, args.log_level.upper()))

    env = BalatroEnv(
        deck_type=DeckType[args.deck.upper()],
        seed=args.seed,
    )

    curriculum_wrapper: CurriculumWrapper | None = None
    if args.curriculum:
        curriculum_wrapper = CurriculumWrapper(
            env, difficulty=args.initial_difficulty,
        )
        print(
            f"Curriculum enabled — starting difficulty "
            f"{args.initial_difficulty:.2f}",
        )

    wrapped_env = curriculum_wrapper if curriculum_wrapper is not None else env

    orchestrator = TrainingOrchestrator(
        wrapped_env,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
        n_steps=args.n_steps,
        total_timesteps=args.total_timesteps,
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_interval=args.checkpoint_interval,
        use_q_network=args.use_q_network,
        q_temperature=args.q_temperature,
        use_scoring=args.use_scoring,
    )

    if not args.shared_backbone:
        obs_dim = int(
            np.prod(orchestrator.wrapped_env.observation_space.shape),
        )
        action_dim = int(orchestrator.wrapped_env.action_space.n)
        new_net = BalatroActorCritic(
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden_dim=args.hidden_dim,
            shared_backbone=False,
        )
        orchestrator.network = new_net
        orchestrator.tactical_agent = TacticalAgent(
            new_net,
            q_network=orchestrator.q_network,
            temperature=args.q_temperature,
            use_scoring=args.use_scoring,
        )
        orchestrator.strategic_agent = StrategicAgent(new_net)
        orchestrator.ppo.network = new_net
        orchestrator.ppo.optimizer = torch.optim.Adam(
            new_net.parameters(), lr=args.lr,
        )
        orchestrator.ppo.scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                orchestrator.ppo.optimizer,
                T_max=max(args.total_timesteps // args.n_steps, 1),
            )
        )
        print("Using decoupled tactical/strategic backbones")

    orchestrator.ppo.entropy_coeff = args.entropy_coef
    orchestrator.ppo.entropy_floor = args.entropy_floor

    if args.pretrained:
        state_dict = torch.load(
            args.pretrained, map_location="cpu", weights_only=True,
        )
        orchestrator.network.load_state_dict(state_dict, strict=False)
        print(f"Loaded pretrained weights from {args.pretrained}")

    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        orchestrator.network.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded weights from {args.resume}")
        if (
            "q_network_state_dict" in checkpoint
            and orchestrator.q_network is not None
        ):
            orchestrator.q_network.load_state_dict(
                checkpoint["q_network_state_dict"],
            )
            print("Loaded Q-network weights from resume checkpoint")
        if checkpoint.get("training_type") == "behavioral_cloning":
            print(
                "Starting RL fine-tuning from behavioral cloning "
                "initialization",
            )

    if args.use_scoring:
        print("Using deterministic scoring for HAND-phase decisions")
    elif args.use_q_network:
        print("Using TacticalQNetwork for HAND-phase decisions")

    if curriculum_wrapper is not None:
        _train_with_curriculum(
            orchestrator, curriculum_wrapper, args,
        )
    else:
        metrics = orchestrator.train()
        print(f"Training complete — {len(metrics)} iterations.")


def _train_with_curriculum(
    orchestrator: TrainingOrchestrator,
    curriculum: CurriculumWrapper,
    args: argparse.Namespace,
) -> None:
    """Run the training loop with curriculum difficulty scaling."""
    timesteps = 0
    iteration = 0
    win_history: list[bool] = []
    full_difficulty_logged = False

    while timesteps < args.total_timesteps:
        buffer = orchestrator.ppo.collect_rollout()

        for i in range(buffer.pos):
            if buffer.dones[i]:
                win_history.append(bool(buffer.wins[i]))

        metrics = orchestrator.ppo.update(buffer)

        new_diff = curriculum.auto_curriculum(
            win_history,
            threshold=args.difficulty_threshold,
            increment=args.difficulty_increment,
        )

        iteration += 1
        timesteps += args.n_steps
        metrics["iteration"] = float(iteration)
        metrics["timesteps"] = float(timesteps)
        metrics["difficulty"] = new_diff
        orchestrator._metrics_log.append(metrics)

        logger.info(
            "iter=%d  steps=%d  policy_loss=%.4f  value_loss=%.4f  "
            "entropy=%.4f  difficulty=%.2f",
            iteration,
            timesteps,
            metrics["policy_loss"],
            metrics["value_loss"],
            metrics["entropy"],
            new_diff,
        )

        if new_diff >= 1.0 and not full_difficulty_logged:
            print("Full difficulty reached")
            full_difficulty_logged = True

        if iteration % args.checkpoint_interval == 0:
            orchestrator.save_checkpoint(
                orchestrator.checkpoint_dir
                / f"checkpoint_{iteration}.pt",
            )

    orchestrator.save_checkpoint(
        orchestrator.checkpoint_dir / "checkpoint_final.pt",
    )
    print(
        f"Training complete — {len(orchestrator._metrics_log)} iterations.",
    )


if __name__ == "__main__":
    main()
