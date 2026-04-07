"""Evaluation entrypoint for benchmarking agent performance.

CLI for running seeded benchmarks with a trained model or random agent.

Usage:
    python scripts/evaluate.py --n-seeds 10
    python scripts/evaluate.py --model-path checkpoints/checkpoint_final.pt --decks red blue
    python scripts/evaluate.py --output-format json --output-file results.json
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from balatro.agent.networks import BalatroActorCritic, TacticalQNetwork
from balatro.agent.tactical_agent import TacticalAgent
from balatro.engine.models import DeckType, GamePhase
from balatro.env.action_space import TOTAL_ACTIONS
from balatro.env.balatro_env import BalatroEnv
from balatro.env.curriculum import CurriculumWrapper
from balatro.env.wrappers import FlattenObservation
from balatro.evaluation.benchmark import BenchmarkRunner, RandomAgent
from balatro.evaluation.metrics import AggregateStats, BenchmarkResults
from balatro.evaluation.visualizer import format_benchmark_summary

logger = logging.getLogger(__name__)


class TrainedAgent:
    """Agent that uses a trained BalatroActorCritic checkpoint.

    Automatically detects and loads a ``TacticalQNetwork`` from the
    checkpoint when a ``q_network_state_dict`` key is present.

    Parameters
    ----------
    model_path:
        Path to the ``.pt`` checkpoint file.
    obs_dim:
        Observation dimensionality.
    """

    def __init__(
        self,
        model_path: str,
        obs_dim: int | None = None,
        use_scoring: bool | None = None,
    ) -> None:
        if obs_dim is None:
            _env = FlattenObservation(BalatroEnv(seed=0))
            obs_dim = int(np.prod(_env.observation_space.shape))
        self.network = BalatroActorCritic(
            obs_dim=obs_dim, action_dim=TOTAL_ACTIONS,
        )
        checkpoint = torch.load(
            model_path, map_location="cpu", weights_only=False,
        )
        self.network.load_state_dict(checkpoint["network_state_dict"])
        self.network.eval()

        if use_scoring is None:
            use_scoring = bool(checkpoint.get("use_scoring", False))

        self.q_network: TacticalQNetwork | None = None
        if not use_scoring and "q_network_state_dict" in checkpoint:
            self.q_network = TacticalQNetwork(obs_dim=obs_dim)
            self.q_network.load_state_dict(
                checkpoint["q_network_state_dict"],
            )
            self.q_network.eval()

        self._tactical = TacticalAgent(
            self.network,
            q_network=self.q_network,
            temperature=0.0,
            use_scoring=use_scoring,
        )
        self._use_scoring = use_scoring
        self._env: BalatroEnv | None = None

    def set_env(self, env: BalatroEnv) -> None:
        """Bind the agent to an environment for game-state access."""
        self._env = env

    def select_action(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray,
        *,
        deterministic: bool = False,
    ) -> tuple[int, float]:
        """Select an action using the trained policy."""
        if self._use_scoring and self._env is not None:
            if (
                self._env.game is not None
                and self._env.game.state_manager.state.game_phase
                == GamePhase.HAND
            ):
                return self._tactical.select_action_scored(
                    obs, action_mask,
                    self._env.game.state_manager.state,
                )

        obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        mask_t = torch.as_tensor(
            action_mask, dtype=torch.float32,
        ).unsqueeze(0)

        with torch.no_grad():
            logits, _ = self.network(obs_t, mask_t)
            dist = torch.distributions.Categorical(logits=logits)
            if deterministic:
                action = logits.argmax(dim=-1)
            else:
                action = dist.sample()
            log_prob = dist.log_prob(action)

        return int(action.item()), float(log_prob.item())


def main() -> None:
    """Parse arguments and run benchmarks."""
    parser = argparse.ArgumentParser(
        description="Evaluate the Balatro agent on seeded benchmarks",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to a trained model checkpoint (omit for random agent)",
    )
    parser.add_argument(
        "--decks",
        type=str,
        nargs="*",
        default=None,
        help="Deck types to evaluate (default: all 15)",
    )
    parser.add_argument(
        "--n-seeds",
        type=int,
        default=10,
        help="Number of seeds per deck (default: 10)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=5000,
        help="Maximum steps per game (default: 5000)",
    )
    parser.add_argument(
        "--output-format",
        type=str,
        choices=["text", "json"],
        default="text",
        help="Output format (default: text)",
    )
    parser.add_argument(
        "--output-file",
        type=str,
        default=None,
        help="File to write results to (default: stdout)",
    )
    parser.add_argument(
        "--difficulty", type=float, default=1.0,
        help="Curriculum difficulty (0.0–1.0, default: 1.0 = full difficulty)",
    )
    parser.add_argument(
        "--use-scoring",
        action="store_true",
        default=None,
        help="Use deterministic scoring for tactical decisions "
        "(auto-detected from checkpoint if omitted)",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="WARNING",
    )
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level.upper()))

    if args.model_path is not None and Path(args.model_path).exists():
        logger.info("Loading trained model from %s", args.model_path)
        agent: Any = TrainedAgent(
            args.model_path, use_scoring=args.use_scoring,
        )
    else:
        if args.model_path is not None:
            logger.warning(
                "Model not found at %s — falling back to random agent",
                args.model_path,
            )
        agent = RandomAgent(seed=0)

    runner = BenchmarkRunner(
        agent=agent,
        n_seeds=args.n_seeds,
        max_steps=args.max_steps,
        difficulty=args.difficulty,
    )

    if args.decks is not None:
        deck_types = [DeckType[d.upper()] for d in args.decks]
    else:
        deck_types = list(DeckType)

    all_results: dict[DeckType, list[Any]] = {}
    for dt in deck_types:
        deck_results = []
        for seed in range(args.n_seeds):
            result = runner.run_single_game(dt, seed)
            deck_results.append(result)
        all_results[dt] = deck_results

    benchmark = BenchmarkResults(per_deck=all_results)

    if args.output_format == "json":
        output = json.dumps(benchmark.summary(), indent=2)
    else:
        parts = []
        for dt in deck_types:
            stats = benchmark.stats_for_deck(dt)
            parts.append(format_benchmark_summary(stats, dt.value))
        overall = benchmark.overall_stats()
        parts.append(format_benchmark_summary(overall, "Overall"))
        output = "\n\n".join(parts)

    if args.output_file:
        with open(args.output_file, "w") as f:
            f.write(output)
        print(f"Results written to {args.output_file}")
    else:
        print(output)


if __name__ == "__main__":
    main()
