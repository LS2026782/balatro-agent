"""Prepare Balatro screenshots for Label Studio import.

Scans the screenshot directory, validates images, and reports statistics.
Creates the annotations output directory if needed.
"""

from __future__ import annotations

import sys
from pathlib import Path

SCREENSHOTS_DIR = Path("vision_data/screenshots")
ANNOTATIONS_DIR = Path("vision_data/annotations")


def main() -> None:
    """Scan screenshots, validate, and report."""
    if not SCREENSHOTS_DIR.exists():
        print(f"ERROR: {SCREENSHOTS_DIR} does not exist.")
        sys.exit(1)

    png_files = sorted(SCREENSHOTS_DIR.glob("*.png"))
    npy_files = sorted(SCREENSHOTS_DIR.glob("*.npy"))
    all_files = png_files + npy_files

    print(f"Screenshot directory: {SCREENSHOTS_DIR.resolve()}")
    print(f"  PNG files found: {len(png_files)}")
    print(f"  NPY files found: {len(npy_files)}")
    print(f"  Total files:     {len(all_files)}")
    print()

    valid = 0
    corrupted = 0
    corrupted_names: list[str] = []

    try:
        from PIL import Image
        use_pil = True
    except ImportError:
        use_pil = False

    for f in all_files:
        if f.suffix == ".npy":
            try:
                import numpy as np
                arr = np.load(str(f))
                if arr.size > 0:
                    valid += 1
                else:
                    corrupted += 1
                    corrupted_names.append(f.name)
            except Exception:
                corrupted += 1
                corrupted_names.append(f.name)
        elif use_pil:
            try:
                with Image.open(f) as img:
                    img.verify()
                valid += 1
            except Exception:
                corrupted += 1
                corrupted_names.append(f.name)
        else:
            if f.stat().st_size > 0:
                valid += 1
            else:
                corrupted += 1
                corrupted_names.append(f.name)

    print(f"Validation results:")
    print(f"  Valid files:     {valid}")
    print(f"  Corrupted files: {corrupted}")

    if corrupted_names:
        print(f"  Corrupted list:")
        for name in corrupted_names[:10]:
            print(f"    - {name}")
        if len(corrupted_names) > 10:
            print(f"    ... and {len(corrupted_names) - 10} more")

    print()

    ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Annotations directory: {ANNOTATIONS_DIR.resolve()} (ready)")

    print()
    print(f"Summary: {valid} valid screenshots ready for annotation.")


if __name__ == "__main__":
    main()
