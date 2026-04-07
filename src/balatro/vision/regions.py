"""Screen region definitions for Balatro UI elements.

Coordinates are loaded from ``config/default.yaml`` (section
``regions``).  The defaults are calibrated for a **1920 x 1080**
Balatro window.  Use ``scale_regions()`` to adapt to a different
resolution, or provide a ``config/user.yaml`` overlay.

See AUDIT_REMEDIATION_GUIDE.md § "Decoupling Magic Numbers from
Business Logic" for rationale.
"""

from __future__ import annotations

from dataclasses import dataclass

from balatro.config import cfg


@dataclass
class ScreenRegion:
    """A rectangular region of the game window."""

    x: int
    y: int
    width: int
    height: int

    def scaled(self, sx: float, sy: float) -> ScreenRegion:
        """Return a new region scaled by ``(sx, sy)`` factors."""
        return ScreenRegion(
            x=int(self.x * sx),
            y=int(self.y * sy),
            width=int(self.width * sx),
            height=int(self.height * sy),
        )

    def as_slice(self) -> tuple[slice, slice]:
        """Return numpy-style ``(row_slice, col_slice)`` for frame cropping."""
        return (
            slice(self.y, self.y + self.height),
            slice(self.x, self.x + self.width),
        )


# -------------------------------------------------------------------
# Load base resolution and region definitions from config
# -------------------------------------------------------------------

BASE_WIDTH: int = cfg.regions.base_width
BASE_HEIGHT: int = cfg.regions.base_height


def _build_regions() -> dict[str, ScreenRegion]:
    """Convert the YAML region definitions into ScreenRegion objects."""
    result: dict[str, ScreenRegion] = {}
    for name, coords in cfg.regions.definitions.items():
        x, y, w, h = coords
        result[str(name)] = ScreenRegion(x=x, y=y, width=w, height=h)
    return result


REGIONS: dict[str, ScreenRegion] = _build_regions()


def scale_regions(
    target_width: int,
    target_height: int,
) -> dict[str, ScreenRegion]:
    """Return a copy of ``REGIONS`` scaled to a different resolution."""
    sx = target_width / BASE_WIDTH
    sy = target_height / BASE_HEIGHT
    return {name: region.scaled(sx, sy) for name, region in REGIONS.items()}
