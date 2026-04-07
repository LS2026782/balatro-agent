"""Play a single game step-by-step, writing live state to live_state.json.

Loads a trained checkpoint and runs the agent against the headless engine.
After each step, the current game state is written to ``live_state.json``
in the project root so an external viewer can display it in real time.
A one-line summary is also printed to the terminal.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from balatro.agent.networks import BalatroActorCritic, TacticalQNetwork
from balatro.agent.strategic_agent import StrategicAgent
from balatro.agent.tactical_agent import TacticalAgent
from balatro.engine.models import DeckType, GamePhase
from balatro.env.action_space import TOTAL_ACTIONS, decode_action
from balatro.env.balatro_env import BalatroEnv
from balatro.env.curriculum import CurriculumWrapper
from balatro.env.wrappers import FlattenObservation


def _card_display(card: Any) -> str:
    """Format a Card as 'Rank of Suit', e.g. 'Ace of Spades'."""
    return f"{card.rank.name.title()} of {card.suit.name.title()}"


def _action_summary(decoded: dict[str, Any]) -> str:
    """One-line human-readable action description."""
    atype = decoded.get("type", "?")
    if atype == "play_hand":
        indices = decoded.get("card_indices", [])
        return f"play cards {indices}"
    if atype == "discard":
        indices = decoded.get("card_indices", [])
        return f"discard cards {indices}"
    if atype == "select_blind":
        return decoded.get("action", "?")
    if atype in ("buy", "sell", "reroll", "exit"):
        idx = decoded.get("target_index", "")
        return f"{atype}" + (f" #{idx}" if idx != "" else "")
    return str(decoded)


def _build_state_dict(
    step_number: int,
    state: Any,
    decoded_action: dict[str, Any],
    reward: float,
    score_change: int,
    money_change: int,
    done: bool,
    value_estimate: float,
) -> dict[str, Any]:
    """Build a JSON-serializable state dict matching replay step structure."""
    return {
        "step_number": step_number,
        "phase": state.game_phase.value,
        "ante": state.current_ante,
        "round": state.round_number,
        "blind": state.current_blind.name.lower(),
        "hand": [_card_display(c) for c in state.hand],
        "jokers": [{"name": j.name} for j in state.jokers],
        "money": state.money,
        "score": state.current_score,
        "blind_target": state.blind_target,
        "hands_remaining": state.hands_remaining,
        "discards_remaining": state.discards_remaining,
        "action_chosen": decoded_action,
        "value_estimate": round(value_estimate, 6),
        "result": {
            "reward": round(reward, 6),
            "score_change": score_change,
            "money_change": money_change,
            "done": done,
        },
    }


def play_live(
    model_path: str,
    deck: str = "red",
    seed: int = 42,
    difficulty: float = 1.0,
    delay: float = 0.5,
    max_steps: int = 1000,
    hidden_dim: int = 512,
    n_layers: int = 4,
    use_scoring: bool = False,
    output_path: str = "live_state.json",
) -> None:
    """Play one game step-by-step, writing state to *output_path* each step."""
    deck_type = DeckType[deck.upper()]

    env = BalatroEnv(deck_type=deck_type, seed=seed)
    game_env: BalatroEnv | CurriculumWrapper = env
    if difficulty < 1.0:
        game_env = CurriculumWrapper(env, difficulty=difficulty)
    wrapped = FlattenObservation(game_env)
    obs_dim = int(np.prod(wrapped.observation_space.shape))

    network = BalatroActorCritic(
        obs_dim=obs_dim,
        action_dim=TOTAL_ACTIONS,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
    )

    checkpoint = torch.load(
        model_path, map_location="cpu", weights_only=False,
    )
    if "network_state_dict" in checkpoint:
        network.load_state_dict(checkpoint["network_state_dict"])
    elif "model_state_dict" in checkpoint:
        network.load_state_dict(checkpoint["model_state_dict"])
    else:
        network.load_state_dict(checkpoint)
    network.eval()

    q_network: TacticalQNetwork | None = None
    if isinstance(checkpoint, dict) and "q_network_state_dict" in checkpoint:
        q_network = TacticalQNetwork(
            obs_dim=obs_dim, hidden_dim=hidden_dim,
        )
        q_network.load_state_dict(checkpoint["q_network_state_dict"])
        q_network.eval()

    if not use_scoring and isinstance(checkpoint, dict):
        use_scoring = bool(checkpoint.get("use_scoring", False))

    tactical = TacticalAgent(
        network, q_network=q_network, temperature=0.0,
        use_scoring=use_scoring,
    )
    strategic = StrategicAgent(network)

    out = Path(output_path)

    obs_dict, info = game_env.reset(seed=seed)
    obs_flat = wrapped.observation(obs_dict)
    state = env.game.state_manager.state

    print(
        f"=== Live game: deck={deck} seed={seed} "
        f"difficulty={difficulty} scoring={use_scoring} ===",
    )

    step_number = 0
    while state.game_phase != GamePhase.GAME_OVER and step_number < max_steps:
        action_mask = info.get(
            "action_mask",
            np.ones(TOTAL_ACTIONS, dtype=np.float32),
        )
        is_hand = state.game_phase == GamePhase.HAND

        obs_t = torch.as_tensor(
            obs_flat, dtype=torch.float32,
        ).unsqueeze(0)
        mask_t = torch.as_tensor(
            action_mask, dtype=torch.float32,
        ).unsqueeze(0)

        with torch.no_grad():
            net_phase = "tactical" if is_hand else "strategic"
            _, value = network(obs_t, mask_t, phase=net_phase)
        value_estimate = float(value.item())

        if is_hand and tactical.use_scoring:
            action_idx, _ = tactical.select_action_scored(
                obs_flat, action_mask, state,
            )
        elif is_hand:
            action_idx, _ = tactical.select_action(
                obs_flat, action_mask, deterministic=True,
            )
        else:
            action_idx, _ = strategic.select_action(
                obs_flat, action_mask, deterministic=True,
            )

        decoded_action = decode_action(action_idx)
        pre_score = state.current_score
        pre_money = state.money

        obs_dict, reward, terminated, truncated, info = game_env.step(
            action_idx,
        )
        obs_flat = wrapped.observation(obs_dict)
        state = env.game.state_manager.state
        done = terminated or truncated

        score_change = state.current_score - pre_score
        money_change = state.money - pre_money

        state_dict = _build_state_dict(
            step_number, state, decoded_action,
            float(reward), score_change, money_change,
            done, value_estimate,
        )

        with open(out, "w", encoding="utf-8") as f:
            json.dump(state_dict, f, indent=2, ensure_ascii=False)

        action_str = _action_summary(decoded_action)
        phase = state.game_phase.value
        joker_str = (
            f" jokers=[{', '.join(j.name for j in state.jokers)}]"
            if state.jokers else ""
        )
        print(
            f"[{step_number:4d}] {phase:<14s} "
            f"ante={state.current_ante} "
            f"score={state.current_score:>6d}/{state.blind_target:<6d} "
            f"${state.money:<3d} "
            f"hands={state.hands_remaining} "
            f"disc={state.discards_remaining} "
            f"| {action_str}"
            f"{joker_str}",
        )

        step_number += 1

        if done:
            break

        if delay > 0:
            time.sleep(delay)

    won = info.get("won", False)
    result = "WIN" if won else "LOSS"
    print(
        f"\n=== Game over: {result} at ante {state.current_ante} "
        f"({step_number} steps) ===",
    )


def main() -> None:
    """Parse arguments and run the live game."""
    parser = argparse.ArgumentParser(
        description="Play a game live, writing state to live_state.json",
    )
    parser.add_argument(
        "--model-path", type=str, required=True,
        help="Path to the checkpoint .pt file",
    )
    parser.add_argument("--deck", type=str, default="red")
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Game seed (default: 42)",
    )
    parser.add_argument(
        "--difficulty", type=float, default=1.0,
        help="Curriculum difficulty (0.0-1.0, default: 1.0)",
    )
    parser.add_argument(
        "--delay", type=float, default=0.5,
        help="Seconds to pause between steps (default: 0.5)",
    )
    parser.add_argument(
        "--max-steps", type=int, default=1000,
        help="Maximum steps before termination (default: 1000)",
    )
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument(
        "--use-scoring",
        action="store_true",
        default=False,
        help="Force deterministic scoring for tactical decisions "
        "(auto-detected from checkpoint if omitted)",
    )
    parser.add_argument(
        "--output", type=str, default="live_state.json",
        help="Path to write live state JSON (default: live_state.json)",
    )
    args = parser.parse_args()

    play_live(
        model_path=args.model_path,
        deck=args.deck,
        seed=args.seed,
        difficulty=args.difficulty,
        delay=args.delay,
        max_steps=args.max_steps,
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
        use_scoring=args.use_scoring,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
