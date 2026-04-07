"""Auto-submit the top 500 highest-quality pre-annotated tasks as annotations.

Scores each task by AIRI model confidence, box count reasonableness,
and class diversity, then converts the best predictions into annotations.

Usage:
    python scripts/auto_submit_top500.py           # dry-run (summary only)
    python scripts/auto_submit_top500.py --submit   # actually submit
"""

from __future__ import annotations

import argparse
import time
from collections import Counter

from tqdm import tqdm

from balatro.vision.api_client import LabelStudioClient

TOP_N = 500


# -------------------------------------------------------------------
# Scoring
# -------------------------------------------------------------------

def score_task(prediction: dict) -> tuple[float, dict]:
    """Score a prediction's quality. Returns (score, metadata_dict)."""
    results = prediction.get("result", [])
    if not results:
        return -1.0, {}

    confidences = [r.get("score", 0.5) for r in results]
    avg_confidence = sum(confidences) / len(confidences)

    high_conf_count = sum(1 for c in confidences if c >= 0.5)
    high_conf_ratio = high_conf_count / len(confidences)

    box_count = len(results)
    if 15 <= box_count <= 30:
        count_bonus = 1.0
    elif 10 <= box_count <= 40:
        count_bonus = 0.7
    elif 5 <= box_count <= 50:
        count_bonus = 0.4
    else:
        count_bonus = 0.1

    classes_present: set[str] = set()
    for r in results:
        labels = r.get("value", {}).get("rectanglelabels", [])
        classes_present.update(labels)

    diversity_bonus = 0.0
    if "playing_card" in classes_present:
        diversity_bonus += 0.5
    if "joker_card" in classes_present:
        diversity_bonus += 0.3
    if "ui_button" in classes_present:
        diversity_bonus += 0.2

    score = (
        avg_confidence * 2.0
        + high_conf_ratio * 1.5
        + count_bonus * 1.0
        + diversity_bonus * 1.0
    )

    meta = {
        "avg_confidence": avg_confidence,
        "high_conf_ratio": high_conf_ratio,
        "box_count": box_count,
        "classes": classes_present,
        "count_bonus": count_bonus,
        "diversity_bonus": diversity_bonus,
    }
    return score, meta


# -------------------------------------------------------------------
# Summary
# -------------------------------------------------------------------

def print_summary(
    scored: list[tuple[float, dict, dict]],
) -> None:
    """Print summary statistics for the selected tasks."""
    scores = [s for s, _, _ in scored]
    metas = [m for _, _, m in scored]

    total_boxes = sum(m["box_count"] for m in metas)
    avg_conf = sum(m["avg_confidence"] for m in metas) / len(metas)

    class_counter: Counter[str] = Counter()
    gameplay_count = 0
    for m in metas:
        for cls in m["classes"]:
            class_counter[cls] += 1
        if "playing_card" in m["classes"] and "joker_card" in m["classes"]:
            gameplay_count += 1

    print()
    print("=" * 60)
    print(f"TOP {len(scored)} TASKS SELECTED")
    print("=" * 60)
    print(f"  Score range: {min(scores):.3f} — {max(scores):.3f}")
    print(f"  Avg confidence: {avg_conf:.3f}")
    print(f"  Avg box count: {total_boxes / len(scored):.1f}")
    print()
    print("  Class presence (how many of the 500 images contain each class):")
    for cls, count in class_counter.most_common():
        print(f"    {cls}: {count}")
    print()
    print(f"  Tasks with playing_card + joker_card: {gameplay_count} / {len(scored)}")
    print()

    quartiles = [
        scores[0],
        scores[len(scores) // 4],
        scores[len(scores) // 2],
        scores[3 * len(scores) // 4],
        scores[-1],
    ]
    print("  Score distribution (min, Q1, median, Q3, max):")
    print(
        f"    {quartiles[4]:.3f}  {quartiles[3]:.3f}  "
        f"{quartiles[2]:.3f}  {quartiles[1]:.3f}  {quartiles[0]:.3f}"
    )
    print()


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Auto-submit top 500 pre-annotated tasks",
    )
    parser.add_argument(
        "--submit", action="store_true",
        help="Actually submit annotations (default is dry-run)",
    )
    parser.add_argument(
        "--top-n", type=int, default=TOP_N,
        help="Number of top tasks to select (default 500)",
    )
    args = parser.parse_args()

    print("Connecting to Label Studio...")
    client = LabelStudioClient()
    print()

    print("Retrieving all tasks (this may take a minute)...")
    tasks = client.get_all_tasks()
    print(f"Retrieved {len(tasks)} tasks")

    has_results = False
    for t in tasks[:5]:
        preds = t.get("predictions", [])
        if preds and preds[-1].get("result"):
            has_results = True
            break

    if not has_results:
        print("Predictions lack result data in bulk fetch — fetching individually...")
        enriched: list[dict] = []
        for t in tqdm(tasks, desc="Fetching predictions"):
            preds = client.fetch_task_predictions(t["id"])
            t["predictions"] = preds
            enriched.append(t)
        tasks = enriched

    print("\nScoring tasks...")
    scored: list[tuple[float, dict, dict]] = []
    skipped = 0

    for task in tasks:
        preds = task.get("predictions", [])
        if not preds:
            skipped += 1
            continue
        prediction = preds[-1]
        score, meta = score_task(prediction)
        if score > 0:
            scored.append((score, task, meta))
        else:
            skipped += 1

    scored.sort(key=lambda x: x[0], reverse=True)
    print(f"Scored {len(scored)} tasks ({skipped} skipped, no predictions)")

    all_scores = [s for s, _, _ in scored]
    if all_scores:
        score_std = (
            sum((s - sum(all_scores) / len(all_scores)) ** 2 for s in all_scores)
            / len(all_scores)
        ) ** 0.5
        print(f"Score std dev: {score_std:.4f}")

    top = scored[: args.top_n]
    if len(top) < args.top_n:
        print(f"WARNING: Only {len(top)} tasks available (requested {args.top_n})")

    print_summary(top)

    if not args.submit:
        print("Dry run — pass --submit to actually create annotations.")
        return

    print(f"Submitting {len(top)} annotations...")
    success = 0
    failed = 0
    failed_ids: list[int] = []

    for _score, task, _meta in tqdm(top, desc="Submitting annotations"):
        prediction = task["predictions"][-1]
        ok = client.submit_annotation(task["id"], prediction.get("result", []))
        if ok:
            success += 1
        else:
            failed += 1
            failed_ids.append(task["id"])
            time.sleep(0.1)

    print(f"\nDone! {success} submitted, {failed} failed.")
    if failed_ids:
        print(
            f"Failed task IDs: {failed_ids[:20]}"
            f"{'...' if len(failed_ids) > 20 else ''}"
        )


if __name__ == "__main__":
    main()
