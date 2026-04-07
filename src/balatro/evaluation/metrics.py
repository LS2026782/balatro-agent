"""Win rate, score differential, and performance metric tracking.

Provides data classes for individual run results and aggregate
statistics across multiple seeded evaluations.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Any

from balatro.engine.models import DeckType


@dataclass
class RunResult:
    """Outcome of a single complete game run.

    Attributes
    ----------
    deck_type:
        Which of the 15 decks was used.
    seed:
        Seed that produced this run (for reproducibility).
    won:
        Whether the agent cleared Ante 8.
    final_ante:
        The last ante the agent reached (1–8, or 9 if won).
    final_score:
        Cumulative score at the end of the run.
    total_rounds:
        Number of rounds played (blind encounters).
    ante_scores:
        Per-ante score history ``{ante_number: best_score_in_ante}``.
    """

    deck_type: DeckType
    seed: int
    won: bool
    final_ante: int
    final_score: int
    total_rounds: int
    ante_scores: dict[int, int] = field(default_factory=dict)


@dataclass
class MatchResult:
    """Result of a best-of-N match on a single deck type.

    Attributes
    ----------
    wins:
        Number of games won.
    losses:
        Number of games lost.
    won_match:
        Whether the agent won the match (majority wins).
    """

    wins: int
    losses: int
    won_match: bool


@dataclass
class AggregateStats:
    """Descriptive statistics computed over a list of ``RunResult`` s.

    All numeric statistics default to ``0.0`` when the input list is
    empty.
    """

    count: int
    win_rate: float
    mean_final_ante: float
    median_final_ante: float
    std_final_ante: float
    mean_final_score: float
    median_final_score: float
    std_final_score: float
    mean_total_rounds: float
    ci_95_win_rate: tuple[float, float] = (0.0, 0.0)

    @staticmethod
    def from_results(results: list[RunResult]) -> AggregateStats:
        """Compute aggregate statistics from a list of run results."""
        n = len(results)
        if n == 0:
            return AggregateStats(
                count=0,
                win_rate=0.0,
                mean_final_ante=0.0,
                median_final_ante=0.0,
                std_final_ante=0.0,
                mean_final_score=0.0,
                median_final_score=0.0,
                std_final_score=0.0,
                mean_total_rounds=0.0,
                ci_95_win_rate=(0.0, 0.0),
            )

        wins = sum(1 for r in results if r.won)
        win_rate = wins / n

        antes = [r.final_ante for r in results]
        scores = [float(r.final_score) for r in results]
        rounds = [float(r.total_rounds) for r in results]

        mean_ante = statistics.mean(antes)
        median_ante = statistics.median(antes)
        std_ante = statistics.pstdev(antes) if n > 1 else 0.0

        mean_score = statistics.mean(scores)
        median_score = statistics.median(scores)
        std_score = statistics.pstdev(scores) if n > 1 else 0.0

        mean_rounds = statistics.mean(rounds)

        ci_low, ci_high = _wilson_ci(wins, n)

        return AggregateStats(
            count=n,
            win_rate=win_rate,
            mean_final_ante=mean_ante,
            median_final_ante=median_ante,
            std_final_ante=std_ante,
            mean_final_score=mean_score,
            median_final_score=median_score,
            std_final_score=std_score,
            mean_total_rounds=mean_rounds,
            ci_95_win_rate=(ci_low, ci_high),
        )


@dataclass
class BenchmarkResults:
    """Full benchmark results across all deck types.

    Attributes
    ----------
    per_deck:
        Mapping from deck type to a list of individual run results.
    """

    per_deck: dict[DeckType, list[RunResult]]

    @property
    def all_results(self) -> list[RunResult]:
        """Flatten all per-deck results into a single list."""
        out: list[RunResult] = []
        for deck_results in self.per_deck.values():
            out.extend(deck_results)
        return out

    def stats_for_deck(self, deck_type: DeckType) -> AggregateStats:
        """Compute aggregate statistics for a specific deck type."""
        return AggregateStats.from_results(
            self.per_deck.get(deck_type, []),
        )

    def overall_stats(self) -> AggregateStats:
        """Compute aggregate statistics across all decks."""
        return AggregateStats.from_results(self.all_results)

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary dict."""
        out: dict[str, Any] = {}
        overall = self.overall_stats()
        out["overall"] = {
            "count": overall.count,
            "win_rate": overall.win_rate,
            "mean_final_ante": overall.mean_final_ante,
            "ci_95_win_rate": list(overall.ci_95_win_rate),
        }
        out["per_deck"] = {}
        for dt, results in self.per_deck.items():
            stats = AggregateStats.from_results(results)
            out["per_deck"][dt.value] = {
                "count": stats.count,
                "win_rate": stats.win_rate,
                "mean_final_ante": stats.mean_final_ante,
            }
        return out


def _wilson_ci(
    successes: int,
    total: int,
    z: float = 1.96,
) -> tuple[float, float]:
    """Wilson score 95 % confidence interval for a proportion."""
    if total == 0:
        return (0.0, 0.0)
    p_hat = successes / total
    denom = 1 + z * z / total
    centre = p_hat + z * z / (2 * total)
    spread = z * math.sqrt(
        (p_hat * (1 - p_hat) + z * z / (4 * total)) / total,
    )
    low = max(0.0, (centre - spread) / denom)
    high = min(1.0, (centre + spread) / denom)
    return (low, high)
