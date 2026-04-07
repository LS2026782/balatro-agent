"""Tests for the evaluation and interpretability framework (Phase 13).

Covers:
- ``RunResult`` and ``MatchResult`` dataclass construction
- ``AggregateStats`` computation from synthetic data
- ``BenchmarkRunner`` single game and best-of-five with a random agent
- ``BenchmarkResults`` per-deck and overall statistics
- ``DecisionExplainer`` graceful handling of missing shap/lime
- ``_feature_names`` builder
- ``visualizer`` text formatting
"""

from __future__ import annotations

import numpy as np
import pytest

from balatro.engine.models import DeckType
from balatro.evaluation.metrics import (
    AggregateStats,
    BenchmarkResults,
    MatchResult,
    RunResult,
)
from balatro.evaluation.benchmark import BenchmarkRunner, RandomAgent
from balatro.evaluation.visualizer import (
    format_benchmark_summary,
    format_decision_summary,
    format_run_result_summary,
)
from balatro.evaluation._feature_names import build_feature_names


# =======================================================================
# RunResult tests
# =======================================================================


class TestRunResult:
    """RunResult dataclass construction and fields."""

    def test_basic_construction(self) -> None:
        r = RunResult(
            deck_type=DeckType.RED,
            seed=42,
            won=True,
            final_ante=9,
            final_score=50000,
            total_rounds=24,
        )
        assert r.deck_type == DeckType.RED
        assert r.seed == 42
        assert r.won is True
        assert r.final_ante == 9
        assert r.final_score == 50000
        assert r.total_rounds == 24
        assert r.ante_scores == {}

    def test_with_ante_scores(self) -> None:
        r = RunResult(
            deck_type=DeckType.BLUE,
            seed=0,
            won=False,
            final_ante=3,
            final_score=1000,
            total_rounds=8,
            ante_scores={1: 300, 2: 600, 3: 1000},
        )
        assert len(r.ante_scores) == 3
        assert r.ante_scores[2] == 600

    def test_loss_result(self) -> None:
        r = RunResult(
            deck_type=DeckType.GREEN,
            seed=99,
            won=False,
            final_ante=2,
            final_score=500,
            total_rounds=5,
        )
        assert r.won is False
        assert r.final_ante == 2


# =======================================================================
# MatchResult tests
# =======================================================================


class TestMatchResult:
    """MatchResult dataclass construction."""

    def test_win(self) -> None:
        m = MatchResult(wins=3, losses=2, won_match=True)
        assert m.wins == 3
        assert m.losses == 2
        assert m.won_match is True

    def test_loss(self) -> None:
        m = MatchResult(wins=1, losses=4, won_match=False)
        assert m.won_match is False

    def test_sweep(self) -> None:
        m = MatchResult(wins=5, losses=0, won_match=True)
        assert m.wins == 5
        assert m.losses == 0


# =======================================================================
# AggregateStats tests
# =======================================================================


class TestAggregateStats:
    """Aggregate statistics from synthetic run data."""

    def _make_results(
        self, n: int, *, win_fraction: float = 0.5,
    ) -> list[RunResult]:
        results = []
        for i in range(n):
            won = i < int(n * win_fraction)
            results.append(RunResult(
                deck_type=DeckType.RED,
                seed=i,
                won=won,
                final_ante=9 if won else 3,
                final_score=50000 if won else 1000,
                total_rounds=24 if won else 8,
            ))
        return results

    def test_empty_results(self) -> None:
        stats = AggregateStats.from_results([])
        assert stats.count == 0
        assert stats.win_rate == 0.0
        assert stats.mean_final_ante == 0.0

    def test_all_wins(self) -> None:
        results = self._make_results(10, win_fraction=1.0)
        stats = AggregateStats.from_results(results)
        assert stats.count == 10
        assert stats.win_rate == 1.0
        assert stats.mean_final_ante == 9.0

    def test_all_losses(self) -> None:
        results = self._make_results(10, win_fraction=0.0)
        stats = AggregateStats.from_results(results)
        assert stats.win_rate == 0.0
        assert stats.mean_final_ante == 3.0

    def test_mixed_results(self) -> None:
        results = self._make_results(20, win_fraction=0.5)
        stats = AggregateStats.from_results(results)
        assert stats.count == 20
        assert stats.win_rate == pytest.approx(0.5)
        assert stats.mean_final_ante == pytest.approx(6.0)

    def test_std_nonzero(self) -> None:
        results = self._make_results(20, win_fraction=0.5)
        stats = AggregateStats.from_results(results)
        assert stats.std_final_ante > 0
        assert stats.std_final_score > 0

    def test_confidence_interval_range(self) -> None:
        results = self._make_results(100, win_fraction=0.6)
        stats = AggregateStats.from_results(results)
        ci_low, ci_high = stats.ci_95_win_rate
        assert 0.0 <= ci_low <= stats.win_rate
        assert stats.win_rate <= ci_high <= 1.0

    def test_single_result(self) -> None:
        results = self._make_results(1, win_fraction=1.0)
        stats = AggregateStats.from_results(results)
        assert stats.count == 1
        assert stats.win_rate == 1.0
        assert stats.std_final_ante == 0.0

    def test_median(self) -> None:
        results = self._make_results(20, win_fraction=0.5)
        stats = AggregateStats.from_results(results)
        assert stats.median_final_ante in (3.0, 6.0, 9.0)
        assert stats.median_final_score >= 0


# =======================================================================
# BenchmarkResults tests
# =======================================================================


class TestBenchmarkResults:
    """BenchmarkResults aggregation."""

    def _make_benchmark(self) -> BenchmarkResults:
        per_deck = {}
        for dt in [DeckType.RED, DeckType.BLUE]:
            results = [
                RunResult(
                    deck_type=dt, seed=i,
                    won=(i % 2 == 0), final_ante=9 if i % 2 == 0 else 4,
                    final_score=50000 if i % 2 == 0 else 2000,
                    total_rounds=24 if i % 2 == 0 else 10,
                )
                for i in range(10)
            ]
            per_deck[dt] = results
        return BenchmarkResults(per_deck=per_deck)

    def test_all_results_count(self) -> None:
        bm = self._make_benchmark()
        assert len(bm.all_results) == 20

    def test_per_deck_stats(self) -> None:
        bm = self._make_benchmark()
        stats = bm.stats_for_deck(DeckType.RED)
        assert stats.count == 10
        assert stats.win_rate == pytest.approx(0.5)

    def test_overall_stats(self) -> None:
        bm = self._make_benchmark()
        overall = bm.overall_stats()
        assert overall.count == 20
        assert overall.win_rate == pytest.approx(0.5)

    def test_missing_deck_stats(self) -> None:
        bm = self._make_benchmark()
        stats = bm.stats_for_deck(DeckType.GREEN)
        assert stats.count == 0

    def test_summary_json(self) -> None:
        bm = self._make_benchmark()
        s = bm.summary()
        assert "overall" in s
        assert "per_deck" in s
        assert s["overall"]["count"] == 20


# =======================================================================
# RandomAgent tests
# =======================================================================


class TestRandomAgent:
    """Random agent for benchmark baseline."""

    def test_select_action_valid(self) -> None:
        agent = RandomAgent(seed=42)
        mask = np.zeros(496, dtype=np.float32)
        mask[0] = 1
        mask[5] = 1
        action, lp = agent.select_action(
            np.zeros(100, dtype=np.float32), mask,
        )
        assert action in (0, 5)
        assert isinstance(lp, float)

    def test_empty_mask_returns_zero(self) -> None:
        agent = RandomAgent(seed=0)
        mask = np.zeros(496, dtype=np.float32)
        action, _ = agent.select_action(
            np.zeros(100, dtype=np.float32), mask,
        )
        assert action == 0

    def test_deterministic_with_seed(self) -> None:
        mask = np.ones(496, dtype=np.float32)
        obs = np.zeros(100, dtype=np.float32)
        a1 = RandomAgent(seed=7)
        a2 = RandomAgent(seed=7)
        act1, _ = a1.select_action(obs, mask)
        act2, _ = a2.select_action(obs, mask)
        assert act1 == act2


# =======================================================================
# BenchmarkRunner tests
# =======================================================================


class TestBenchmarkRunner:
    """BenchmarkRunner integration tests with a random agent."""

    def test_single_game_returns_run_result(self) -> None:
        agent = RandomAgent(seed=0)
        runner = BenchmarkRunner(agent, n_seeds=1, max_steps=200)
        result = runner.run_single_game(DeckType.RED, seed=42)
        assert isinstance(result, RunResult)
        assert result.deck_type == DeckType.RED
        assert result.seed == 42
        assert result.final_ante >= 1

    def test_best_of_five_returns_match_result(self) -> None:
        agent = RandomAgent(seed=0)
        runner = BenchmarkRunner(agent, n_seeds=5, max_steps=200)
        match = runner.run_best_of_five(
            DeckType.RED, seeds=[0, 1, 2, 3, 4],
        )
        assert isinstance(match, MatchResult)
        assert match.wins + match.losses == 5
        assert match.won_match == (match.wins >= 3)

    def test_best_of_five_requires_five_seeds(self) -> None:
        agent = RandomAgent(seed=0)
        runner = BenchmarkRunner(agent, n_seeds=1, max_steps=100)
        with pytest.raises(AssertionError):
            runner.run_best_of_five(DeckType.RED, seeds=[0, 1, 2])

    def test_single_game_terminates(self) -> None:
        """Even with max_steps=50, the game loop should not crash."""
        agent = RandomAgent(seed=42)
        runner = BenchmarkRunner(agent, n_seeds=1, max_steps=50)
        result = runner.run_single_game(DeckType.BLUE, seed=0)
        assert isinstance(result, RunResult)


# =======================================================================
# Feature names tests
# =======================================================================


class TestFeatureNames:
    """Human-readable feature name generation."""

    def test_names_count_matches_obs(self) -> None:
        names = build_feature_names()
        from balatro.env.observation import (
            HAND_OBS_SIZE, JOKER_OBS_SIZE, CONSUMABLE_OBS_SIZE,
            DECK_COMPOSITION_SIZE, STATUS_SIZE, NUM_BOSS_BLINDS,
            NUM_HAND_TYPES, NUM_VOUCHERS, SHOP_OBS_SIZE, NUM_DECK_TYPES,
        )
        expected = (
            NUM_BOSS_BLINDS + CONSUMABLE_OBS_SIZE + DECK_COMPOSITION_SIZE
            + NUM_DECK_TYPES + HAND_OBS_SIZE + NUM_HAND_TYPES
            + JOKER_OBS_SIZE + SHOP_OBS_SIZE + STATUS_SIZE + NUM_VOUCHERS
        )
        assert len(names) == expected

    def test_hand_card_names(self) -> None:
        names = build_feature_names()
        hand_names = [n for n in names if n.startswith("hand_card_")]
        assert len(hand_names) > 0
        assert "hand_card_0_rank_0" in hand_names

    def test_status_names(self) -> None:
        names = build_feature_names()
        assert "status_money" in names
        assert "status_ante" in names
        assert "status_phase_hand" in names

    def test_joker_names(self) -> None:
        names = build_feature_names()
        joker_names = [n for n in names if n.startswith("joker_")]
        assert len(joker_names) > 0
        assert "joker_0_id_0" in joker_names

    def test_obs_dim_padding(self) -> None:
        names = build_feature_names(obs_dim=5000)
        assert len(names) >= 5000
        assert names[-1].startswith("feature_") or names[-1].startswith("voucher_")


# =======================================================================
# Interpretability tests
# =======================================================================


class TestInterpretability:
    """DecisionExplainer with graceful fallback for missing packages."""

    def test_shap_graceful_fallback(self) -> None:
        """explain_action raises RuntimeError when shap is missing."""
        from balatro.evaluation import interpretability as interp
        from balatro.agent.networks import BalatroActorCritic

        net = BalatroActorCritic(obs_dim=32, action_dim=10, hidden_dim=16, n_layers=2)
        explainer = interp.DecisionExplainer(net, obs_dim=32)

        if not interp._SHAP_AVAILABLE:
            with pytest.raises(RuntimeError, match="shap"):
                explainer.explain_action(
                    np.zeros(32, dtype=np.float32), action_taken=0,
                )
        else:
            result = explainer.explain_action(
                np.zeros(32, dtype=np.float32), action_taken=0,
            )
            assert "feature_attributions" in result
            assert result["method"] == "shap"

    def test_lime_graceful_fallback(self) -> None:
        """explain_with_lime raises RuntimeError when lime is missing."""
        from balatro.evaluation import interpretability as interp
        from balatro.agent.networks import BalatroActorCritic

        net = BalatroActorCritic(obs_dim=32, action_dim=10, hidden_dim=16, n_layers=2)
        explainer = interp.DecisionExplainer(net, obs_dim=32)

        if not interp._LIME_AVAILABLE:
            with pytest.raises(RuntimeError, match="lime"):
                explainer.explain_with_lime(
                    np.zeros(32, dtype=np.float32), action_taken=0,
                )
        else:
            result = explainer.explain_with_lime(
                np.zeros(32, dtype=np.float32), action_taken=0,
            )
            assert "feature_attributions" in result
            assert result["method"] == "lime"

    def test_availability_properties(self) -> None:
        from balatro.evaluation import interpretability as interp
        from balatro.agent.networks import BalatroActorCritic

        net = BalatroActorCritic(obs_dim=32, action_dim=10, hidden_dim=16, n_layers=2)
        explainer = interp.DecisionExplainer(net, obs_dim=32)
        assert isinstance(explainer.shap_available, bool)
        assert isinstance(explainer.lime_available, bool)


# =======================================================================
# Visualizer tests
# =======================================================================


class TestVisualizer:
    """Text-based decision and benchmark visualisation."""

    def test_decision_summary_format(self) -> None:
        explanation = {
            "feature_attributions": {
                "status_money": 0.5,
                "joker_0_id_1": 0.3,
                "hand_card_0_rank_0": -0.2,
                "status_ante": -0.1,
            },
            "action": 42,
            "method": "test",
        }
        text = format_decision_summary(explanation, top_k=3)
        assert "method: test" in text
        assert "action: 42" in text
        assert "positive" in text.lower()
        assert "negative" in text.lower()
        assert "status_money" in text

    def test_decision_summary_empty_attributions(self) -> None:
        explanation = {
            "feature_attributions": {},
            "action": 0,
            "method": "none",
        }
        text = format_decision_summary(explanation)
        assert "(none)" in text

    def test_run_result_summary(self) -> None:
        r = RunResult(
            deck_type=DeckType.RED,
            seed=42,
            won=True,
            final_ante=9,
            final_score=50000,
            total_rounds=24,
            ante_scores={1: 300, 2: 1000},
        )
        text = format_run_result_summary(r)
        assert "WON" in text
        assert "50,000" in text
        assert "Ante 1" in text

    def test_run_result_loss(self) -> None:
        r = RunResult(
            deck_type=DeckType.BLUE,
            seed=0,
            won=False,
            final_ante=3,
            final_score=500,
            total_rounds=6,
        )
        text = format_run_result_summary(r)
        assert "LOST" in text

    def test_benchmark_summary(self) -> None:
        stats = AggregateStats(
            count=100,
            win_rate=0.65,
            mean_final_ante=7.2,
            median_final_ante=8.0,
            std_final_ante=1.5,
            mean_final_score=35000.0,
            median_final_score=40000.0,
            std_final_score=15000.0,
            mean_total_rounds=20.0,
            ci_95_win_rate=(0.55, 0.74),
        )
        text = format_benchmark_summary(stats, "Red Deck")
        assert "Red Deck" in text
        assert "65.0%" in text
        assert "0.550" in text
        assert "0.740" in text
