"""Decision visualization and reporting tools.

Renders text-based summaries of agent decisions showing the top
contributing features (positive and negative) for a specific action.
"""

from __future__ import annotations

from typing import Any


def format_decision_summary(
    explanation: dict[str, Any],
    *,
    top_k: int = 5,
) -> str:
    """Render a text summary of why the agent chose an action.

    Parameters
    ----------
    explanation:
        Output from ``DecisionExplainer.explain_action`` or
        ``explain_with_lime`` — must contain ``"feature_attributions"``
        (mapping feature names to attribution values), ``"action"``
        (int), and ``"method"`` (str).
    top_k:
        Number of positive and negative contributions to display.

    Returns
    -------
    Multi-line formatted string suitable for console output.
    """
    attributions: dict[str, float] = explanation.get(
        "feature_attributions", {},
    )
    action = explanation.get("action", "?")
    method = explanation.get("method", "unknown")

    sorted_attrs = sorted(
        attributions.items(), key=lambda kv: kv[1], reverse=True,
    )

    positives = [(k, v) for k, v in sorted_attrs if v > 0][:top_k]
    negatives = [(k, v) for k, v in sorted_attrs if v < 0][-top_k:]

    lines: list[str] = [
        f"Decision Explanation (method: {method}, action: {action})",
        "=" * 60,
        "",
        f"Top {top_k} positive contributions:",
        "-" * 40,
    ]
    if positives:
        for name, val in positives:
            lines.append(f"  {name:>40s}  {val:+.6f}")
    else:
        lines.append("  (none)")

    lines.extend([
        "",
        f"Top {top_k} negative contributions:",
        "-" * 40,
    ])
    if negatives:
        for name, val in negatives:
            lines.append(f"  {name:>40s}  {val:+.6f}")
    else:
        lines.append("  (none)")

    lines.append("")
    return "\n".join(lines)


def format_run_result_summary(
    result: Any,
) -> str:
    """Render a short text summary of a ``RunResult``.

    Parameters
    ----------
    result:
        A ``RunResult`` instance.

    Returns
    -------
    Multi-line formatted string.
    """
    outcome = "WON" if result.won else "LOST"
    lines = [
        f"Run Result: {outcome}",
        f"  Deck:          {result.deck_type.value}",
        f"  Seed:          {result.seed}",
        f"  Final Ante:    {result.final_ante}",
        f"  Final Score:   {result.final_score:,}",
        f"  Total Rounds:  {result.total_rounds}",
    ]
    if result.ante_scores:
        lines.append("  Ante Scores:")
        for ante in sorted(result.ante_scores):
            lines.append(
                f"    Ante {ante}: {result.ante_scores[ante]:,}",
            )
    return "\n".join(lines)


def format_benchmark_summary(
    stats: Any,
    deck_label: str = "Overall",
) -> str:
    """Render aggregate statistics as formatted text.

    Parameters
    ----------
    stats:
        An ``AggregateStats`` instance.
    deck_label:
        Label to display (e.g., deck type name or "Overall").

    Returns
    -------
    Multi-line formatted string.
    """
    ci_low, ci_high = stats.ci_95_win_rate
    lines = [
        f"Benchmark Summary: {deck_label}",
        "=" * 50,
        f"  Games:            {stats.count}",
        f"  Win Rate:         {stats.win_rate:.1%}",
        f"  95% CI:           [{ci_low:.3f}, {ci_high:.3f}]",
        f"  Mean Final Ante:  {stats.mean_final_ante:.2f}",
        f"  Std Final Ante:   {stats.std_final_ante:.2f}",
        f"  Mean Score:       {stats.mean_final_score:,.0f}",
        f"  Mean Rounds:      {stats.mean_total_rounds:.1f}",
    ]
    return "\n".join(lines)
