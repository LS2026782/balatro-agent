"""Record complete game replays to JSON using a trained checkpoint.

Loads a checkpoint, plays one or more complete games against the headless
engine, and writes every decision to a structured JSON file in replays/.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime, timezone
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


def _serialize_card(card: Any) -> dict[str, Any]:
    """Convert a Card model to a JSON-safe dictionary."""
    return {
        "rank": card.rank.name,
        "suit": card.suit.name,
        "enhancement": card.enhancement.name,
        "edition": card.edition.name,
        "seal": card.seal.name,
    }


def _serialize_joker(joker: Any) -> dict[str, Any]:
    """Convert a JokerCard model to a JSON-safe dictionary."""
    return {
        "name": joker.name,
        "edition": joker.edition.name,
        "internal_value": joker.internal_value,
        "is_debuffed": joker.is_debuffed,
    }


def _top_action_probs(
    logits: torch.Tensor,
    action_mask: np.ndarray,
    k: int = 10,
) -> list[dict[str, Any]]:
    """Return the top-k legal actions by probability.

    Parameters
    ----------
    logits:
        Raw logits from the network, shape ``(1, action_dim)``.
    action_mask:
        Binary mask where 1 = legal action.
    k:
        Maximum number of top actions to return.
    """
    mask_t = torch.as_tensor(action_mask, dtype=torch.float32).unsqueeze(0)
    masked_logits = logits.clone()
    masked_logits[mask_t == 0] = float("-inf")

    probs = torch.softmax(masked_logits, dim=-1).squeeze(0)

    legal_indices = np.where(action_mask > 0)[0]
    n = min(k, len(legal_indices))
    if n == 0:
        return []

    legal_probs = probs[legal_indices]
    top_relative = torch.topk(legal_probs, n)

    result: list[dict[str, Any]] = []
    for i in range(n):
        abs_idx = int(legal_indices[top_relative.indices[i].item()])
        result.append({
            "action_index": abs_idx,
            "action": decode_action(abs_idx),
            "probability": round(top_relative.values[i].item(), 6),
        })
    return result


def play_game(
    env: BalatroEnv,
    wrapped_env: FlattenObservation,
    network: BalatroActorCritic,
    tactical: TacticalAgent,
    strategic: StrategicAgent,
    seed: int,
    max_steps: int = 1000,
) -> dict[str, Any]:
    """Play one complete game and return the full replay record."""
    obs_dict, info = env.reset(seed=seed)
    obs_flat = wrapped_env.observation(obs_dict)

    state = env.game.state_manager.state
    steps: list[dict[str, Any]] = []
    step_number = 0

    while state.game_phase != GamePhase.GAME_OVER and step_number < max_steps:
        action_mask = info.get(
            "action_mask",
            np.ones(TOTAL_ACTIONS, dtype=np.float32),
        )
        phase_str = state.game_phase.value
        is_hand = state.game_phase == GamePhase.HAND

        obs_t = torch.as_tensor(
            obs_flat, dtype=torch.float32,
        ).unsqueeze(0)
        mask_t = torch.as_tensor(
            action_mask, dtype=torch.float32,
        ).unsqueeze(0)

        network.eval()
        with torch.no_grad():
            net_phase = "tactical" if is_hand else "strategic"
            logits, value = network(obs_t, mask_t, phase=net_phase)

        value_estimate = float(value.item())

        if is_hand and tactical.use_scoring:
            action_idx, _log_prob = tactical.select_action_scored(
                obs_flat, action_mask, state,
            )
        elif is_hand:
            action_idx, _log_prob = tactical.select_action(
                obs_flat, action_mask, deterministic=True,
            )
        else:
            action_idx, _log_prob = strategic.select_action(
                obs_flat, action_mask, deterministic=True,
            )

        action_probs = _top_action_probs(logits, action_mask, k=10)
        decoded_action = decode_action(action_idx)

        pre_score = state.current_score
        pre_money = state.money

        step_record: dict[str, Any] = {
            "step_number": step_number,
            "phase": phase_str,
            "ante": state.current_ante,
            "round": state.round_number,
            "hand": [_card_display(c) for c in state.hand],
            "hand_detail": [_serialize_card(c) for c in state.hand],
            "jokers": [{"name": j.name} for j in state.jokers],
            "jokers_detail": [_serialize_joker(j) for j in state.jokers],
            "money": state.money,
            "score": state.current_score,
            "blind_target": state.blind_target,
            "hands_remaining": state.hands_remaining,
            "discards_remaining": state.discards_remaining,
            "action_chosen": decoded_action,
            "action_probabilities": action_probs,
            "value_estimate": round(value_estimate, 6),
        }

        obs_dict, reward, terminated, truncated, info = env.step(action_idx)
        obs_flat = wrapped_env.observation(obs_dict)
        state = env.game.state_manager.state
        done = terminated or truncated

        step_record["result"] = {
            "reward": round(float(reward), 6),
            "score_change": state.current_score - pre_score,
            "money_change": state.money - pre_money,
            "new_phase": state.game_phase.value,
            "done": done,
        }

        steps.append(step_record)
        step_number += 1

    won = info.get("won", False)

    metadata = {
        "deck_type": env.deck_type.value,
        "seed": seed,
        "final_ante": state.current_ante,
        "total_rounds": state.total_rounds_played,
        "final_score": state.current_score,
        "money": state.money,
        "win": won,
        "total_steps": step_number,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }

    return {"metadata": metadata, "steps": steps}


def record_games(
    model_path: str,
    deck: str = "red",
    seed: int | None = None,
    n_games: int = 1,
    output_dir: str = "replays",
    hidden_dim: int = 512,
    n_layers: int = 4,
    difficulty: float = 1.0,
    max_steps: int = 1000,
    use_scoring: bool = False,
) -> list[Path]:
    """Record n_games and write replay JSON files. Returns paths created."""
    deck_type = DeckType[deck.upper()]

    env = BalatroEnv(deck_type=deck_type, seed=seed or 0)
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

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    if "network_state_dict" in checkpoint:
        network.load_state_dict(checkpoint["network_state_dict"])
    elif "model_state_dict" in checkpoint:
        network.load_state_dict(checkpoint["model_state_dict"])
    else:
        network.load_state_dict(checkpoint)
    network.eval()

    q_network: TacticalQNetwork | None = None
    if isinstance(checkpoint, dict) and "q_network_state_dict" in checkpoint:
        q_network = TacticalQNetwork(obs_dim=obs_dim, hidden_dim=hidden_dim)
        q_network.load_state_dict(checkpoint["q_network_state_dict"])
        q_network.eval()

    if not use_scoring and isinstance(checkpoint, dict):
        use_scoring = bool(checkpoint.get("use_scoring", False))

    tactical = TacticalAgent(
        network, q_network=q_network, temperature=0.0,
        use_scoring=use_scoring,
    )
    strategic = StrategicAgent(network)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    created_files: list[Path] = []

    for game_idx in range(n_games):
        game_seed = seed if seed is not None else random.randint(0, 2**31 - 1)
        if seed is not None and n_games > 1:
            game_seed = seed + game_idx

        replay = play_game(
            game_env, wrapped, network, tactical, strategic, game_seed,
            max_steps=max_steps,
        )

        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        filename = f"replay_{deck}_{game_seed}_{ts}.json"
        filepath = out_path / filename

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(replay, f, indent=2, ensure_ascii=False)

        print(
            f"Game {game_idx + 1}/{n_games}: "
            f"ante={replay['metadata']['final_ante']} "
            f"{'WIN' if replay['metadata']['win'] else 'LOSS'} "
            f"({replay['metadata']['total_steps']} steps) → {filepath}",
        )
        created_files.append(filepath)

    return created_files


def main() -> None:
    """Parse arguments and record games."""
    parser = argparse.ArgumentParser(
        description="Record game replays from a trained checkpoint",
    )
    parser.add_argument(
        "--model-path", type=str, required=True,
        help="Path to the checkpoint .pt file",
    )
    parser.add_argument("--deck", type=str, default="red")
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Game seed (default: random)",
    )
    parser.add_argument("--n-games", type=int, default=1)
    parser.add_argument("--output-dir", type=str, default="replays")
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument(
        "--difficulty", type=float, default=1.0,
        help="Curriculum difficulty (0.0–1.0, default: 1.0 = full difficulty)",
    )
    parser.add_argument(
        "--max-steps", type=int, default=1000,
        help="Maximum steps per game before early termination (default: 1000)",
    )
    parser.add_argument(
        "--use-scoring",
        action="store_true",
        default=False,
        help="Force deterministic scoring for tactical decisions "
        "(auto-detected from checkpoint if omitted)",
    )
    args = parser.parse_args()

    record_games(
        model_path=args.model_path,
        deck=args.deck,
        seed=args.seed,
        n_games=args.n_games,
        output_dir=args.output_dir,
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
        difficulty=args.difficulty,
        max_steps=args.max_steps,
        use_scoring=args.use_scoring,
    )


if __name__ == "__main__":
    main()
