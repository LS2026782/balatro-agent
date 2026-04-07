"""Tests for the centralised configuration system (Remediation Item 4).

Covers:
- ``load_config`` loading from default.yaml
- User overlay merging
- Programmatic overrides
- Frozen (read-only) config
- ``regions.py`` loading region definitions from config
- ``action_space.py`` loading structural params from config
- Config values match the legacy hardcoded values
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
from omegaconf import OmegaConf, ReadonlyConfigError

from balatro.config import cfg, load_config, reload_config
from balatro.vision.regions import (
    BASE_HEIGHT,
    BASE_WIDTH,
    REGIONS,
    ScreenRegion,
    scale_regions,
)
from balatro.env.action_space import (
    BLIND_SELECT_OFFSET,
    DISCARD_OFFSET,
    NUM_CARD_COMBOS,
    PACK_SELECT_OFFSET,
    PACK_SKIP_OFFSET,
    PLAY_OFFSET,
    SHOP_BUY_OFFSET,
    SHOP_EXIT_OFFSET,
    SHOP_REROLL_OFFSET,
    SHOP_SELL_OFFSET,
    TOTAL_ACTIONS,
)


# =======================================================================
# Config loader tests
# =======================================================================


class TestLoadConfig:
    """Tests for load_config and the cfg singleton."""

    def test_default_loads(self) -> None:
        """Default config loads without error and has expected sections."""
        assert "regions" in cfg
        assert "action_space" in cfg

    def test_regions_section_has_base_dims(self) -> None:
        assert cfg.regions.base_width == 1920
        assert cfg.regions.base_height == 1080

    def test_regions_section_has_definitions(self) -> None:
        assert "hand_area" in cfg.regions.definitions
        assert "score_display" in cfg.regions.definitions
        assert "money_display" in cfg.regions.definitions

    def test_action_space_section(self) -> None:
        assert cfg.action_space.max_hand_cards == 8
        assert cfg.action_space.max_combo_select == 5
        assert cfg.action_space.shop_buy_count == 5

    def test_config_is_readonly(self) -> None:
        """The singleton config must be frozen."""
        with pytest.raises(ReadonlyConfigError):
            cfg.regions.base_width = 9999  # type: ignore[misc]

    def test_missing_default_raises(self) -> None:
        """load_config raises FileNotFoundError for missing dir."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(FileNotFoundError):
                load_config(config_dir=tmpdir)

    def test_user_overlay_merges(self) -> None:
        """A user.yaml overlay merges on top of default.yaml."""
        with tempfile.TemporaryDirectory() as tmpdir:
            default = Path(tmpdir) / "default.yaml"
            user = Path(tmpdir) / "user.yaml"

            default.write_text(
                "regions:\n"
                "  base_width: 1920\n"
                "  base_height: 1080\n"
                "  definitions:\n"
                "    score_display: [50, 418, 425, 80]\n"
                "action_space:\n"
                "  max_hand_cards: 8\n",
            )
            user.write_text(
                "regions:\n"
                "  base_width: 2560\n"
                "  base_height: 1440\n",
            )

            merged = load_config(config_dir=tmpdir)
            assert merged.regions.base_width == 2560
            assert merged.regions.base_height == 1440
            assert merged.regions.definitions.score_display == [
                50, 418, 425, 80,
            ]

    def test_programmatic_overrides(self) -> None:
        """Overrides dict merges on top of file config."""
        merged = load_config(overrides={
            "regions": {"base_width": 3840},
        })
        assert merged.regions.base_width == 3840
        assert merged.regions.base_height == 1080


# =======================================================================
# Regions module tests — values match legacy hardcoded constants
# =======================================================================


class TestRegionsFromConfig:
    """Verify regions.py reads from config correctly."""

    def test_base_resolution(self) -> None:
        assert BASE_WIDTH == 1920
        assert BASE_HEIGHT == 1080

    def test_all_regions_loaded(self) -> None:
        expected = {
            "hand_area", "joker_rack", "score_display",
            "blind_target", "money_display", "hands_remaining",
            "discards_remaining", "ante_display", "shop_slots",
            "consumable_slots", "boss_blind_icon", "play_button",
            "discard_button", "reroll_button", "phase_indicator",
        }
        assert set(REGIONS.keys()) == expected

    def test_region_types(self) -> None:
        for name, region in REGIONS.items():
            assert isinstance(region, ScreenRegion), (
                f"{name} is {type(region)}, expected ScreenRegion"
            )

    def test_score_display_coords(self) -> None:
        """Verify a specific region matches the expected coordinates."""
        r = REGIONS["score_display"]
        assert (r.x, r.y, r.width, r.height) == (50, 418, 425, 80)

    def test_hand_area_coords(self) -> None:
        r = REGIONS["hand_area"]
        assert (r.x, r.y, r.width, r.height) == (300, 750, 1320, 200)

    def test_scale_regions_halves(self) -> None:
        """Scaling to 960×540 should halve all coordinates."""
        scaled = scale_regions(960, 540)
        original = REGIONS["hand_area"]
        half = scaled["hand_area"]
        assert half.x == original.x // 2
        assert half.y == original.y // 2
        assert half.width == original.width // 2
        assert half.height == original.height // 2


# =======================================================================
# Action space module tests — values match legacy hardcoded constants
# =======================================================================


class TestActionSpaceFromConfig:
    """Verify action_space.py reads from config correctly."""

    def test_total_actions_unchanged(self) -> None:
        assert TOTAL_ACTIONS == 496

    def test_combo_count_unchanged(self) -> None:
        assert NUM_CARD_COMBOS == 218

    def test_offsets_unchanged(self) -> None:
        """All offsets must match the legacy hardcoded values."""
        assert PLAY_OFFSET == 0
        assert DISCARD_OFFSET == 218
        assert BLIND_SELECT_OFFSET == 436
        assert SHOP_BUY_OFFSET == 438
        assert SHOP_SELL_OFFSET == 443
        assert SHOP_REROLL_OFFSET == 448
        assert SHOP_EXIT_OFFSET == 489
        assert PACK_SELECT_OFFSET == 490
        assert PACK_SKIP_OFFSET == 495

    def test_config_values_match(self) -> None:
        """Config params match the values that produce 496 actions."""
        assert cfg.action_space.max_hand_cards == 8
        assert cfg.action_space.max_combo_select == 5
        assert cfg.action_space.blind_select_count == 2
        assert cfg.action_space.shop_buy_count == 5
        assert cfg.action_space.shop_sell_count == 5
        assert cfg.action_space.shop_reroll_count == 1
        assert cfg.action_space.shop_rearrange_count == 20
        assert cfg.action_space.shop_exit_count == 1
        assert cfg.action_space.pack_select_count == 5
        assert cfg.action_space.pack_skip_count == 1
