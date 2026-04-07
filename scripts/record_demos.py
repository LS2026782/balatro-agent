"""Record human Balatro gameplay as demonstrations.

Usage:
    python scripts/record_demos.py --deck red
    python scripts/record_demos.py --stats
"""

from __future__ import annotations

import argparse

from balatro.imitation.demo_database import DemoDatabase


def main() -> None:
    """CLI entrypoint for demonstration recording."""
    parser = argparse.ArgumentParser(
        description="Record Balatro gameplay as demonstrations",
    )
    parser.add_argument(
        "--deck", type=str, default="unknown",
        help="Deck type being played",
    )
    parser.add_argument(
        "--fps", type=int, default=4,
        help="Screen capture rate",
    )
    parser.add_argument(
        "--db", type=str, default="data/demonstrations.db",
        help="Database path",
    )
    parser.add_argument(
        "--stats", action="store_true",
        help="Print database stats and exit",
    )
    args = parser.parse_args()

    if args.stats:
        db = DemoDatabase(args.db)
        stats = db.get_stats()
        print("Demonstration Database Stats:")
        print(f"  Total runs: {stats['total_runs']}")
        print(f"  Total transitions: {stats['total_transitions']}")
        print(f"  Wins: {stats['wins']}, Losses: {stats['losses']}")
        print(f"  Win rate: {stats['win_rate']:.1%}")
        print(f"  Transitions per phase: {stats['transitions_per_phase']}")
        return

    from balatro.imitation.recorder import DemoRecorder
    recorder = DemoRecorder(db_path=args.db, capture_fps=args.fps)
    recorder.record_loop(deck_type=args.deck)


if __name__ == "__main__":
    main()
