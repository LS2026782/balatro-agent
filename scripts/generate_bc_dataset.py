"""Generate a behavioral-cloning dataset from the heuristic agent.

Runs the ``HeuristicAgent`` through complete games and records every
HAND-phase decision as a training example.  The output is a compressed
``.npz`` file containing four arrays:

* ``observations`` — ``(N, obs_dim)`` float32
* ``card_masks``   — ``(N, 8)`` float32 (binary 0/1)
* ``modes``        — ``(N,)`` int64 (0 = play, 1 = discard)
* ``action_masks`` — ``(N, 496)`` float32

where *N* is the total number of HAND-phase steps across all games.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from balatro.agent.heuristic_agent import HeuristicAgent
from balatro.engine.models import DeckType, GamePhase
from balatro.env.action_space import (
    DISCARD_OFFSET,
    PLAY_OFFSET,
    TOTAL_ACTIONS,
    decode_action,
)
from balatro.env.balatro_env import BalatroEnv
from balatro.env.wrappers import FlattenObservation


def _action_to_card_mask_and_mode(
    action_idx: int,
) -> tuple[np.ndarray, int]:
    """Convert a flat play/discard action to (card_mask, mode)."""
    decoded = decode_action(action_idx)
    indices = decoded.get("card_indices", [])
    mode = 0 if decoded.get("type") == "play_hand" else 1

    card_mask = np.zeros(8, dtype=np.float32)
    for idx in indices:
        if 0 <= idx < 8:
            card_mask[idx] = 1.0

    return card_mask, mode


def generate_dataset(
    n_games: int,
    deck: str,
    seed: int,
    output: str,
    *,
    print_progress: bool = True,
) -> Path:
    """Play *n_games* and save the HAND-phase dataset to *output*."""
    agent = HeuristicAgent()
    deck_type = DeckType[deck.upper()]

    obs_list: list[np.ndarray] = []
    card_mask_list: list[np.ndarray] = []
    mode_list: list[int] = []
    action_mask_list: list[np.ndarray] = []

    t0 = time.time()

    for game_idx in range(n_games):
        game_seed = seed + game_idx
        env = BalatroEnv(deck_type=deck_type, seed=game_seed)
        wrapped = FlattenObservation(env)

        obs_dict, info = env.reset(seed=game_seed)
        flat_obs = wrapped.observation(obs_dict)
        action_mask = info["action_mask"].astype(np.float32)

        assert env.game is not None

        for _ in range(2000):
            state = env.game.state_manager.state

            if state.game_phase == GamePhase.HAND:
                action = agent.select_action(state, action_mask)
                cm, mode = _action_to_card_mask_and_mode(action)

                obs_list.append(flat_obs.copy())
                card_mask_list.append(cm)
                mode_list.append(mode)
                action_mask_list.append(action_mask.copy())
            else:
                action = agent.select_action(state, action_mask)

            obs_dict, _reward, terminated, truncated, info = env.step(action)
            flat_obs = wrapped.observation(obs_dict)
            action_mask = info["action_mask"].astype(np.float32)

            if terminated or truncated:
                break

        if print_progress and (game_idx + 1) % 500 == 0:
            elapsed = time.time() - t0
            print(
                f"  [{game_idx + 1}/{n_games}] "
                f"{len(obs_list)} steps  ({elapsed:.1f}s)",
            )

    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    obs_dim = flat_obs.shape[0]  # noqa: F821 — guaranteed ≥1 game
    observations = np.array(obs_list, dtype=np.float32)
    card_masks = np.array(card_mask_list, dtype=np.float32)
    modes = np.array(mode_list, dtype=np.int64)
    action_masks = np.array(action_mask_list, dtype=np.float32)

    np.savez_compressed(
        str(out_path),
        observations=observations,
        card_masks=card_masks,
        modes=modes,
        action_masks=action_masks,
    )

    file_size_mb = out_path.stat().st_size / (1024 * 1024)
    n_steps = len(obs_list)
    elapsed = time.time() - t0
    if print_progress:
        print(
            f"\nDone — {n_games} games, {n_steps} HAND steps recorded.\n"
            f"  File: {out_path}  ({file_size_mb:.1f} MB)\n"
            f"  Mean steps/game: {n_steps / max(n_games, 1):.1f}\n"
            f"  Elapsed: {elapsed:.1f}s",
        )

    return out_path


def main() -> None:
    """Parse CLI arguments and generate the dataset."""
    parser = argparse.ArgumentParser(
        description="Generate behavioral-cloning dataset from the heuristic agent",
    )
    parser.add_argument(
        "--n-games", type=int, default=5000,
        help="Number of complete games to play (default: 5000)",
    )
    parser.add_argument(
        "--output", type=str, default="data/bc_dataset.npz",
        help="Output .npz file path (default: data/bc_dataset.npz)",
    )
    parser.add_argument(
        "--deck", type=str, default="red",
        help="Deck type (default: red)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Starting seed, incremented per game (default: 42)",
    )
    args = parser.parse_args()

    generate_dataset(
        n_games=args.n_games,
        deck=args.deck,
        seed=args.seed,
        output=args.output,
    )


if __name__ == "__main__":
    main()
