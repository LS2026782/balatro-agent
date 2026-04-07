"""Screenshot collection tool for building the YOLO training dataset.

Captures frames at a configurable interval while Balatro is running
and saves them with timestamps to ``vision_data/screenshots/``.

Usage:
    python scripts/collect_vision_data.py --duration 300 --interval 2.0
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np

from balatro.vision.capture import ScreenCapture

logger = logging.getLogger(__name__)


def collect_screenshots(
    output_dir: str = "vision_data/screenshots",
    duration: float = 60.0,
    interval: float = 2.0,
) -> int:
    """Capture screenshots at a regular interval.

    Parameters
    ----------
    output_dir:
        Directory to save screenshots into.
    duration:
        Total collection duration in seconds.
    interval:
        Seconds between captures.

    Returns
    -------
    Number of screenshots captured.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    capture = ScreenCapture(target_fps=1)
    start_time = time.time()
    count = 0

    print(f"Collecting screenshots for {duration}s at {interval}s intervals.")
    print(f"Output: {out_path.resolve()}")
    print("Press Ctrl+C to stop early.\n")

    try:
        while time.time() - start_time < duration:
            loop_start = time.time()

            try:
                frame = capture.capture_frame()
            except Exception as exc:
                logger.warning("Capture failed: %s", exc)
                time.sleep(interval)
                continue

            if frame is None or frame.size == 0:
                logger.debug("Empty frame, skipping")
                time.sleep(interval)
                continue

            timestamp = int(time.time() * 1000)
            filename = out_path / f"balatro_{timestamp}.png"

            try:
                import cv2
                cv2.imwrite(str(filename), frame)
                count += 1
                elapsed_total = time.time() - start_time
                print(
                    f"  [{count}] Saved {filename.name} "
                    f"({elapsed_total:.0f}s / {duration:.0f}s)",
                )
            except ImportError:
                raw_path = out_path / f"balatro_{timestamp}.npy"
                np.save(str(raw_path), frame)
                count += 1
                logger.info(
                    "cv2 not available; saved raw numpy array to %s",
                    raw_path,
                )

            elapsed = time.time() - loop_start
            sleep_time = max(0.0, interval - elapsed)
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\nCollection stopped by user.")

    print(f"\nDone. Captured {count} screenshots.")
    return count


def main() -> None:
    """Parse arguments and run screenshot collection."""
    parser = argparse.ArgumentParser(
        description="Collect Balatro screenshots for YOLO training",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="vision_data/screenshots",
        help="Directory to save screenshots (default: vision_data/screenshots)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=60.0,
        help="Collection duration in seconds (default: 60)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help="Seconds between captures (default: 2.0)",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
    )
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level.upper()))

    collect_screenshots(
        output_dir=args.output_dir,
        duration=args.duration,
        interval=args.interval,
    )


if __name__ == "__main__":
    main()
