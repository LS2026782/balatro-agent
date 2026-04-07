"""Tests for Phase 10: Computer Vision Pipeline.

All tests run without a live Balatro window or a trained YOLO model.
Synthetic images with known content are used where needed.
"""

from __future__ import annotations

import numpy as np
import pytest

import cv2

from balatro.vision.regions import (
    BASE_HEIGHT,
    BASE_WIDTH,
    REGIONS,
    ScreenRegion,
    scale_regions,
)
from balatro.vision.detector import (
    DETECTION_CLASSES,
    BalatroDetector,
    Detection,
)
from balatro.vision.ocr import (
    BalatroOCR,
    _parse_number_text,
    preprocess_for_ocr,
)
from balatro.vision.ocr_backend import (
    OCRBackend,
    OnnxBackend,
    PaddleBackend,
    _build_batch,
    _ctc_greedy_decode,
    _preprocess_crop,
    create_backend,
)
from balatro.vision.template_matcher import MatchResult, TemplateMatcher
from balatro.vision.state_parser import OBSERVATION_KEYS, VisionStateParser
from balatro.vision.capture import ScreenCapture


# =====================================================================
# ScreenRegion + scale_regions()
# =====================================================================


class TestScreenRegion:
    def test_creation(self) -> None:
        r = ScreenRegion(100, 200, 300, 400)
        assert r.x == 100
        assert r.y == 200
        assert r.width == 300
        assert r.height == 400

    def test_scaled(self) -> None:
        r = ScreenRegion(100, 200, 300, 400)
        s = r.scaled(0.5, 0.5)
        assert s.x == 50
        assert s.y == 100
        assert s.width == 150
        assert s.height == 200

    def test_scaled_identity(self) -> None:
        r = ScreenRegion(100, 200, 300, 400)
        s = r.scaled(1.0, 1.0)
        assert s == r

    def test_as_slice(self) -> None:
        r = ScreenRegion(10, 20, 30, 40)
        row_s, col_s = r.as_slice()
        assert row_s == slice(20, 60)
        assert col_s == slice(10, 40)


class TestScaleRegions:
    def test_same_resolution(self) -> None:
        scaled = scale_regions(BASE_WIDTH, BASE_HEIGHT)
        for name, region in scaled.items():
            assert region == REGIONS[name]

    def test_half_resolution(self) -> None:
        scaled = scale_regions(960, 540)
        for name, region in scaled.items():
            orig = REGIONS[name]
            assert region.x == int(orig.x * 0.5)
            assert region.y == int(orig.y * 0.5)
            assert region.width == int(orig.width * 0.5)
            assert region.height == int(orig.height * 0.5)

    def test_all_regions_present(self) -> None:
        scaled = scale_regions(1280, 720)
        assert set(scaled.keys()) == set(REGIONS.keys())

    def test_2k_resolution(self) -> None:
        scaled = scale_regions(2560, 1440)
        ratio_x = 2560 / BASE_WIDTH
        ratio_y = 1440 / BASE_HEIGHT
        for name, region in scaled.items():
            orig = REGIONS[name]
            assert region.x == int(orig.x * ratio_x)
            assert region.y == int(orig.y * ratio_y)


class TestRegionsCompleteness:
    def test_required_regions_exist(self) -> None:
        required = [
            "hand_area", "joker_rack", "score_display", "blind_target",
            "money_display", "hands_remaining", "discards_remaining",
            "ante_display", "shop_slots", "consumable_slots",
            "boss_blind_icon",
        ]
        for name in required:
            assert name in REGIONS, f"Missing region: {name}"

    def test_all_regions_positive_dimensions(self) -> None:
        for name, region in REGIONS.items():
            assert region.width > 0, f"{name} has non-positive width"
            assert region.height > 0, f"{name} has non-positive height"

    def test_all_regions_within_bounds(self) -> None:
        for name, region in REGIONS.items():
            assert region.x >= 0, f"{name} has negative x"
            assert region.y >= 0, f"{name} has negative y"
            assert region.x + region.width <= BASE_WIDTH, (
                f"{name} exceeds screen width"
            )
            assert region.y + region.height <= BASE_HEIGHT, (
                f"{name} exceeds screen height"
            )


# =====================================================================
# Detection dataclass
# =====================================================================


class TestDetection:
    def test_construction(self) -> None:
        d = Detection(
            class_name="playing_card",
            confidence=0.95,
            bbox=(100, 200, 300, 400),
            class_id=0,
        )
        assert d.class_name == "playing_card"
        assert d.confidence == 0.95
        assert d.bbox == (100, 200, 300, 400)
        assert d.class_id == 0

    def test_default_class_id(self) -> None:
        d = Detection(class_name="joker_card", confidence=0.8, bbox=(0, 0, 1, 1))
        assert d.class_id == 0

    def test_detection_classes_list(self) -> None:
        assert len(DETECTION_CLASSES) >= 7
        assert "playing_card" in DETECTION_CLASSES
        assert "joker_card" in DETECTION_CLASSES
        assert "ui_button" in DETECTION_CLASSES


class TestBalatroDetector:
    def test_fallback_mode(self) -> None:
        det = BalatroDetector(
            model_path="nonexistent_model.pt", allow_fallback=True,
        )
        assert det.is_fallback is True

    def test_fallback_returns_empty(self) -> None:
        det = BalatroDetector(
            model_path="nonexistent_model.pt", allow_fallback=True,
        )
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        result = det.detect(frame)
        assert result == []


# =====================================================================
# Strict initialisation tests (Remediation Item 8)
# =====================================================================


class TestStrictInitialisation:
    """Verify that missing models raise RuntimeError by default."""

    def test_detector_raises_without_model(self) -> None:
        with pytest.raises(RuntimeError, match="YOLO model not found"):
            BalatroDetector(model_path="nonexistent_model.pt")

    def test_detector_allows_fallback(self) -> None:
        det = BalatroDetector(
            model_path="nonexistent_model.pt", allow_fallback=True,
        )
        assert det.is_fallback is True

    def test_onnx_backend_raises_without_model(self) -> None:
        with pytest.raises(RuntimeError):
            OnnxBackend(model_path="nonexistent.onnx")

    def test_onnx_backend_allows_fallback(self) -> None:
        backend = OnnxBackend(
            model_path="nonexistent.onnx", allow_fallback=True,
        )
        assert backend.is_available is False

    def test_paddle_backend_raises_without_paddle(self) -> None:
        try:
            import paddleocr  # noqa: F401
            pytest.skip("PaddleOCR is installed — cannot test failure path")
        except ImportError:
            pass
        with pytest.raises(RuntimeError, match="PaddleOCR not available"):
            PaddleBackend()

    def test_paddle_backend_allows_fallback(self) -> None:
        backend = PaddleBackend(allow_fallback=True)
        assert isinstance(backend, OCRBackend)

    def test_create_backend_raises_when_nothing_available(self) -> None:
        with pytest.raises(RuntimeError, match="No OCR backend available"):
            create_backend(allow_fallback=False)

    def test_create_backend_allows_fallback(self) -> None:
        backend = create_backend(allow_fallback=True)
        assert isinstance(backend, OCRBackend)

    def test_balatro_ocr_raises_by_default(self) -> None:
        with pytest.raises(RuntimeError):
            BalatroOCR()

    def test_balatro_ocr_allows_fallback(self) -> None:
        ocr = BalatroOCR(allow_fallback=True)
        assert isinstance(ocr, BalatroOCR)

    def test_vision_state_parser_raises_by_default(self) -> None:
        with pytest.raises(RuntimeError):
            VisionStateParser()

    def test_vision_state_parser_allows_fallback(self) -> None:
        parser = VisionStateParser(allow_fallback=True)
        assert parser.detector is not None


# =====================================================================
# OCR preprocessing and number parsing
# =====================================================================


class TestOCRPreprocessing:
    def test_preprocess_output_shape(self) -> None:
        img = np.random.randint(0, 256, (50, 200, 3), dtype=np.uint8)
        result = preprocess_for_ocr(img)
        assert result.ndim == 2
        assert result.shape == (50, 200)

    def test_preprocess_grayscale_input(self) -> None:
        gray = np.random.randint(0, 256, (50, 200), dtype=np.uint8)
        result = preprocess_for_ocr(gray)
        assert result.ndim == 2

    def test_preprocess_binary_output(self) -> None:
        img = np.random.randint(0, 256, (50, 200, 3), dtype=np.uint8)
        result = preprocess_for_ocr(img)
        unique = np.unique(result)
        assert set(unique.tolist()).issubset({0, 255})

    def test_preprocess_empty_image(self) -> None:
        empty = np.array([], dtype=np.uint8)
        result = preprocess_for_ocr(empty)
        assert result.size == 0

    def test_preprocess_synthetic_text_image(self) -> None:
        """Create a synthetic image with white text on black and verify
        preprocessing produces a clean binary image."""
        img = np.zeros((60, 200, 3), dtype=np.uint8)
        cv2.putText(img, "12345", (10, 45), cv2.FONT_HERSHEY_SIMPLEX,
                     1.5, (255, 255, 255), 3)
        result = preprocess_for_ocr(img)
        assert result.ndim == 2
        assert np.any(result > 0)


class TestParseNumberText:
    def test_plain_number(self) -> None:
        assert _parse_number_text("1234") == 1234

    def test_comma_separated(self) -> None:
        assert _parse_number_text("1,234,567") == 1234567

    def test_dollar_sign(self) -> None:
        assert _parse_number_text("$500") == 500

    def test_common_ocr_misreads(self) -> None:
        assert _parse_number_text("l23") == 123  # l → 1
        assert _parse_number_text("O5") == 5     # O → 0

    def test_empty_string(self) -> None:
        assert _parse_number_text("") is None

    def test_non_numeric(self) -> None:
        assert _parse_number_text("abc") is None

    def test_negative_number(self) -> None:
        assert _parse_number_text("-42") == -42


class TestBalatroOCR:
    def test_ocr_graceful_without_paddle(self) -> None:
        """OCR should not crash even if PaddleOCR is not installed."""
        ocr = BalatroOCR(allow_fallback=True)
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        result = ocr.read_money(frame)
        if not ocr.is_available:
            assert result is None

    def test_read_regions_batch_returns_dict(self) -> None:
        """Batch method returns a dict keyed by region name."""
        ocr = BalatroOCR(allow_fallback=True)
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        keys = ["money_display", "score_display"]
        result = ocr.read_regions_batch(frame, keys)
        assert isinstance(result, dict)
        assert set(result.keys()) == set(keys)

    def test_read_regions_batch_unavailable_returns_none(self) -> None:
        """When backend is unavailable, batch returns None for all keys."""

        class _StubBackend:
            @property
            def is_available(self) -> bool:
                return False

            def recognize_batch(
                self, crops: list[np.ndarray],
            ) -> list[None]:
                return [None] * len(crops)

        ocr = BalatroOCR(backend=_StubBackend())
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        keys = ["money_display", "score_display", "blind_target"]
        result = ocr.read_regions_batch(frame, keys)
        assert all(v is None for v in result.values())

    def test_read_regions_batch_with_mock_backend(self) -> None:
        """Batch method correctly parses text from a mock backend."""

        class _MockBackend:
            @property
            def is_available(self) -> bool:
                return True

            def recognize_batch(
                self, crops: list[np.ndarray],
            ) -> list[str | None]:
                return ["$42", "1,234", None]

        ocr = BalatroOCR(backend=_MockBackend())
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        keys = ["money_display", "score_display", "blind_target"]
        result = ocr.read_regions_batch(frame, keys)
        assert result["money_display"] == 42
        assert result["score_display"] == 1234
        assert result["blind_target"] is None

    def test_backend_receives_correct_crop_count(self) -> None:
        """Backend.recognize_batch is called with exactly len(keys) crops."""
        call_log: list[int] = []

        class _CountingBackend:
            @property
            def is_available(self) -> bool:
                return True

            def recognize_batch(
                self, crops: list[np.ndarray],
            ) -> list[str | None]:
                call_log.append(len(crops))
                return [None] * len(crops)

        ocr = BalatroOCR(backend=_CountingBackend())
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        keys = ["money_display", "score_display", "blind_target",
                "hands_remaining", "discards_remaining", "ante_display"]
        ocr.read_regions_batch(frame, keys)
        assert call_log == [6]

    def test_custom_backend_via_constructor(self) -> None:
        """BalatroOCR accepts a custom OCRBackend at construction."""

        class _CustomBackend:
            @property
            def is_available(self) -> bool:
                return True

            def recognize_batch(
                self, crops: list[np.ndarray],
            ) -> list[str | None]:
                return ["99"] * len(crops)

        ocr = BalatroOCR(backend=_CustomBackend())
        assert ocr.is_available is True
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        assert ocr.read_money(frame) == 99


# =====================================================================
# OCR backends
# =====================================================================


class TestOCRBackendProtocol:
    def test_paddle_backend_satisfies_protocol(self) -> None:
        assert isinstance(PaddleBackend, type)
        backend = PaddleBackend(allow_fallback=True)
        assert isinstance(backend, OCRBackend)

    def test_onnx_backend_satisfies_protocol(self) -> None:
        assert isinstance(OnnxBackend, type)
        backend = OnnxBackend(allow_fallback=True)
        assert isinstance(backend, OCRBackend)

    def test_create_backend_returns_protocol(self) -> None:
        backend = create_backend(allow_fallback=True)
        assert isinstance(backend, OCRBackend)


class TestPaddleBackend:
    def test_graceful_without_paddle(self) -> None:
        backend = PaddleBackend(allow_fallback=True)
        crops = [np.zeros((50, 200, 3), dtype=np.uint8)]
        results = backend.recognize_batch(crops)
        assert len(results) == 1
        if not backend.is_available:
            assert results[0] is None

    def test_empty_batch(self) -> None:
        backend = PaddleBackend(allow_fallback=True)
        results = backend.recognize_batch([])
        assert results == []


class TestOnnxBackend:
    def test_graceful_without_model(self) -> None:
        """OnnxBackend reports unavailable when no model file exists."""
        backend = OnnxBackend(
            model_path="nonexistent.onnx", allow_fallback=True,
        )
        assert backend.is_available is False
        crops = [np.zeros((50, 200, 3), dtype=np.uint8)]
        results = backend.recognize_batch(crops)
        assert results == [None]

    def test_empty_batch(self) -> None:
        backend = OnnxBackend(allow_fallback=True)
        results = backend.recognize_batch([])
        assert results == []


class TestOnnxPreprocessing:
    def test_preprocess_crop_shape(self) -> None:
        crop = np.random.randint(0, 256, (40, 120, 3), dtype=np.uint8)
        result = _preprocess_crop(crop, target_height=48)
        assert result.shape[0] == 3
        assert result.shape[1] == 48
        assert result.dtype == np.float32

    def test_preprocess_crop_normalisation_range(self) -> None:
        crop = np.random.randint(0, 256, (30, 100, 3), dtype=np.uint8)
        result = _preprocess_crop(crop, target_height=48)
        assert result.min() >= -1.0 - 1e-6
        assert result.max() <= 1.0 + 1e-6

    def test_preprocess_crop_grayscale_input(self) -> None:
        crop = np.random.randint(0, 256, (40, 120), dtype=np.uint8)
        result = _preprocess_crop(crop, target_height=48)
        assert result.shape[0] == 3
        assert result.shape[1] == 48

    def test_preprocess_crop_empty(self) -> None:
        crop = np.zeros((0, 0, 3), dtype=np.uint8)
        result = _preprocess_crop(crop, target_height=48)
        assert result.shape == (3, 48, 1)

    def test_build_batch_shape(self) -> None:
        crops = [
            np.random.randint(0, 256, (30, 100, 3), dtype=np.uint8),
            np.random.randint(0, 256, (40, 150, 3), dtype=np.uint8),
            np.random.randint(0, 256, (50, 80, 3), dtype=np.uint8),
        ]
        batch = _build_batch(crops, target_height=48)
        assert batch.shape[0] == 3
        assert batch.shape[2] == 48
        assert batch.dtype == np.float32

    def test_build_batch_padding(self) -> None:
        """Narrower crops are zero-padded to the max width in the batch."""
        narrow = np.ones((48, 50, 3), dtype=np.uint8) * 128
        wide = np.ones((48, 100, 3), dtype=np.uint8) * 128
        batch = _build_batch([narrow, wide], target_height=48)
        max_w = batch.shape[3]
        assert max_w == 100


class TestCTCDecode:
    def test_simple_decode(self) -> None:
        char_dict = list("0123456789")
        logits = np.zeros((6, 11), dtype=np.float32)
        logits[0, 2] = 10.0  # '1'
        logits[1, 3] = 10.0  # '2'
        logits[2, 4] = 10.0  # '3'
        logits[3, 0] = 10.0  # blank
        logits[4, 5] = 10.0  # '4'
        logits[5, 5] = 10.0  # duplicate '4' → suppressed
        result = _ctc_greedy_decode(logits, char_dict)
        assert result == "1234"

    def test_all_blanks(self) -> None:
        char_dict = list("0123456789")
        logits = np.zeros((5, 11), dtype=np.float32)
        logits[:, 0] = 10.0
        result = _ctc_greedy_decode(logits, char_dict)
        assert result == ""

    def test_repeated_chars_with_blank_separator(self) -> None:
        """Repeated chars separated by blank should both appear."""
        char_dict = list("0123456789")
        logits = np.zeros((5, 11), dtype=np.float32)
        logits[0, 2] = 10.0  # '1'
        logits[1, 2] = 10.0  # duplicate → suppressed
        logits[2, 0] = 10.0  # blank
        logits[3, 2] = 10.0  # '1' again (valid after blank)
        logits[4, 3] = 10.0  # '2'
        result = _ctc_greedy_decode(logits, char_dict)
        assert result == "112"


# =====================================================================
# Template matcher
# =====================================================================


class TestMatchResult:
    def test_construction(self) -> None:
        m = MatchResult(
            template_name="play_button",
            confidence=0.92,
            location=(100, 200),
            size=(50, 30),
        )
        assert m.template_name == "play_button"
        assert m.confidence == 0.92

class TestTemplateMatcher:
    def test_no_templates_dir(self) -> None:
        tm = TemplateMatcher(template_dir="nonexistent_dir")
        assert tm.template_count == 0

    def test_match_missing_template(self) -> None:
        tm = TemplateMatcher(template_dir="nonexistent_dir")
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        result = tm.match(frame, "nonexistent_template")
        assert result is None

    def test_match_all_empty(self) -> None:
        tm = TemplateMatcher(template_dir="nonexistent_dir")
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        results = tm.match_all(frame)
        assert results == []

    def test_detect_phase_none(self) -> None:
        tm = TemplateMatcher(template_dir="nonexistent_dir")
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        phase = tm.detect_phase(frame)
        assert phase is None

    def test_match_with_synthetic_template(self) -> None:
        """Create a synthetic template and verify it matches in a frame."""
        import tempfile, os
        template = np.zeros((30, 50, 3), dtype=np.uint8)
        cv2.rectangle(template, (5, 5), (45, 25), (0, 255, 0), -1)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "green_box.png")
            cv2.imwrite(path, template)

            tm = TemplateMatcher(template_dir=tmpdir)
            assert tm.template_count == 1

            frame = np.zeros((200, 300, 3), dtype=np.uint8)
            frame[50:80, 100:150] = template
            result = tm.match(frame, "green_box", threshold=0.9)
            assert result is not None
            assert result.template_name == "green_box"
            assert result.confidence > 0.9
            assert abs(result.location[0] - 100) <= 1
            assert abs(result.location[1] - 50) <= 1


# =====================================================================
# VisionStateParser — output format
# =====================================================================


class TestVisionStateParser:
    def test_output_has_all_keys(self) -> None:
        parser = VisionStateParser(allow_fallback=True)
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        obs = parser.parse_frame(frame)
        for key in OBSERVATION_KEYS:
            assert key in obs, f"Missing key: {key}"

    def test_output_values_are_numpy(self) -> None:
        parser = VisionStateParser(allow_fallback=True)
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        obs = parser.parse_frame(frame)
        for key, val in obs.items():
            if key.startswith("_"):
                continue
            assert isinstance(val, np.ndarray), (
                f"Key '{key}' is {type(val)}, expected np.ndarray"
            )

    def test_shapes_match_observation_space(self) -> None:
        from balatro.env.observation import (
            CONSUMABLE_OBS_SIZE,
            DECK_COMPOSITION_SIZE,
            HAND_OBS_SIZE,
            JOKER_OBS_SIZE,
            NUM_BOSS_BLINDS,
            NUM_DECK_TYPES,
            NUM_HAND_TYPES,
            NUM_VOUCHERS,
            SHOP_OBS_SIZE,
            STATUS_SIZE,
        )
        parser = VisionStateParser(allow_fallback=True)
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        obs = parser.parse_frame(frame)
        assert obs["hand"].shape == (HAND_OBS_SIZE,)
        assert obs["jokers"].shape == (JOKER_OBS_SIZE,)
        assert obs["consumables"].shape == (CONSUMABLE_OBS_SIZE,)
        assert obs["deck_composition"].shape == (DECK_COMPOSITION_SIZE,)
        assert obs["status"].shape == (STATUS_SIZE,)
        assert obs["boss_blind"].shape == (NUM_BOSS_BLINDS,)
        assert obs["hand_levels"].shape == (NUM_HAND_TYPES,)
        assert obs["vouchers"].shape == (NUM_VOUCHERS,)
        assert obs["shop"].shape == (SHOP_OBS_SIZE,)
        assert obs["deck_type_encoding"].shape == (NUM_DECK_TYPES,)

    def test_status_zeros_on_blank_frame(self) -> None:
        parser = VisionStateParser(allow_fallback=True)
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        obs = parser.parse_frame(frame)
        status = obs["status"]
        assert status[0] == 0.0  # money
        assert status[1] == pytest.approx(1.0 / 8.0)  # ante defaults to 1

    def test_filter_detections(self) -> None:
        region = ScreenRegion(100, 100, 200, 200)
        inside = Detection("playing_card", 0.9, (150, 150, 200, 200))
        outside = Detection("playing_card", 0.9, (50, 50, 80, 80))
        wrong_class = Detection("joker_card", 0.9, (150, 150, 200, 200))
        result = VisionStateParser._filter_detections(
            [inside, outside, wrong_class], "playing_card", region,
        )
        assert len(result) == 1
        assert result[0] is inside


# =====================================================================
# ScreenCapture (limited — no live window required)
# =====================================================================


class TestScreenCapture:
    def test_construction(self) -> None:
        sc = ScreenCapture(target_fps=30)
        assert sc.target_fps == 30

    def test_find_window_returns_tuple(self) -> None:
        sc = ScreenCapture()
        rect = sc.find_game_window()
        assert len(rect) == 4
        assert all(isinstance(v, int) for v in rect)


# =====================================================================
# VisionUtils — centralized bbox drawing and coordinate scaling
# =====================================================================

from balatro.vision.vision_utils import (
    DEFAULT_COLORS,
    OCR_REGION_COLORS,
    draw_bbox,
    draw_detections,
    draw_ocr_regions,
    regions_for_frame,
    scale_box,
    scale_coords,
)


class TestScaleCoords:
    def test_identity(self) -> None:
        sx, sy = scale_coords(1920, 1080, 1920, 1080)
        assert sx == pytest.approx(1.0)
        assert sy == pytest.approx(1.0)

    def test_half_resolution(self) -> None:
        sx, sy = scale_coords(1920, 1080, 960, 540)
        assert sx == pytest.approx(0.5)
        assert sy == pytest.approx(0.5)

    def test_double_resolution(self) -> None:
        sx, sy = scale_coords(1920, 1080, 3840, 2160)
        assert sx == pytest.approx(2.0)
        assert sy == pytest.approx(2.0)

    def test_asymmetric(self) -> None:
        sx, sy = scale_coords(1920, 1080, 960, 1080)
        assert sx == pytest.approx(0.5)
        assert sy == pytest.approx(1.0)


class TestScaleBox:
    def test_identity(self) -> None:
        box = (100, 200, 300, 400)
        assert scale_box(box, 1.0, 1.0) == box

    def test_double(self) -> None:
        assert scale_box((10, 20, 30, 40), 2.0, 2.0) == (20, 40, 60, 80)

    def test_half(self) -> None:
        assert scale_box((100, 200, 300, 400), 0.5, 0.5) == (50, 100, 150, 200)


class TestDrawBbox:
    def test_modifies_frame_in_place(self) -> None:
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        original = frame.copy()
        draw_bbox(frame, (10, 10, 50, 50), "test", color=(0, 255, 0))
        assert not np.array_equal(frame, original)

    def test_custom_color_appears(self) -> None:
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        draw_bbox(frame, (10, 20, 80, 80), "label", color=(0, 0, 255))
        assert frame[:, :, 2].max() > 0


class TestDrawDetections:
    def test_returns_copy(self) -> None:
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        class FakeDet:
            class_name = "playing_card"
            confidence = 0.9
            bbox = (5, 5, 50, 50)

        result = draw_detections(frame, [FakeDet()])
        assert not np.array_equal(result, frame)
        assert np.array_equal(frame, np.zeros((100, 100, 3), dtype=np.uint8))

    def test_empty_detections(self) -> None:
        frame = np.zeros((50, 50, 3), dtype=np.uint8)
        result = draw_detections(frame, [])
        assert np.array_equal(result, frame)

    def test_uses_default_colors(self) -> None:
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        class FakeDet:
            class_name = "joker_card"
            confidence = 0.5
            bbox = (5, 5, 50, 50)

        result = draw_detections(frame, [FakeDet()])
        assert result.sum() > 0


class TestDrawOcrRegions:
    def test_modifies_frame_in_place(self) -> None:
        frame = np.zeros((BASE_HEIGHT, BASE_WIDTH, 3), dtype=np.uint8)
        original = frame.copy()
        draw_ocr_regions(frame)
        assert not np.array_equal(frame, original)

    def test_subset_of_regions(self) -> None:
        frame = np.zeros((BASE_HEIGHT, BASE_WIDTH, 3), dtype=np.uint8)
        draw_ocr_regions(frame, region_names=["score_display"])
        assert frame.sum() > 0


class TestRegionsForFrame:
    def test_canonical_resolution(self) -> None:
        frame = np.zeros((BASE_HEIGHT, BASE_WIDTH, 3), dtype=np.uint8)
        result = regions_for_frame(frame)
        assert result is REGIONS

    def test_different_resolution_returns_scaled(self) -> None:
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        result = regions_for_frame(frame)
        assert result is not REGIONS
        for name in ("score_display", "money_display"):
            if name in result:
                assert isinstance(result[name], ScreenRegion)


# =====================================================================
# LabelStudioClient — centralised API client
# =====================================================================

from unittest.mock import MagicMock, patch
from balatro.vision.api_client import LabelStudioClient, LabelStudioConfig


class TestLabelStudioConfig:
    def test_defaults(self) -> None:
        cfg = LabelStudioConfig()
        assert cfg.url == "http://localhost:8080"
        assert cfg.project_id == 2
        assert isinstance(cfg.email, str)
        assert isinstance(cfg.password, str)

    def test_custom_values(self) -> None:
        cfg = LabelStudioConfig(url="http://example.com", project_id=42)
        assert cfg.url == "http://example.com"
        assert cfg.project_id == 42


class TestLabelStudioClient:
    def test_pre_built_session_skips_auth(self) -> None:
        mock_session = MagicMock()
        client = LabelStudioClient(session=mock_session)
        assert client.session is mock_session
        assert client._authenticated is True

    def test_api_headers_includes_csrf(self) -> None:
        mock_session = MagicMock()
        mock_session.cookies.get.return_value = "test_csrf_token"
        client = LabelStudioClient(session=mock_session)
        headers = client.api_headers()
        assert headers["X-CSRFToken"] == "test_csrf_token"
        assert "Referer" in headers

    def test_get_all_tasks_paginates(self) -> None:
        mock_session = MagicMock()
        mock_session.cookies.get.return_value = ""
        page1 = MagicMock()
        page1.status_code = 200
        page1.json.return_value = [{"id": i} for i in range(100)]
        page2 = MagicMock()
        page2.status_code = 200
        page2.json.return_value = [{"id": i} for i in range(100, 150)]
        mock_session.get.side_effect = [page1, page2]

        client = LabelStudioClient(session=mock_session)
        tasks = client.get_all_tasks()
        assert len(tasks) == 150

    def test_get_annotated_tasks_filters(self) -> None:
        mock_session = MagicMock()
        mock_session.cookies.get.return_value = ""
        response = MagicMock()
        response.status_code = 200
        response.json.return_value = [
            {"id": 1, "annotations": [{"result": []}]},
            {"id": 2},
            {"id": 3, "annotations": []},
        ]
        mock_session.get.return_value = response

        client = LabelStudioClient(session=mock_session)
        tasks = client.get_annotated_tasks()
        assert len(tasks) == 1
        assert tasks[0]["id"] == 1

    def test_push_predictions_counts(self) -> None:
        mock_session = MagicMock()
        mock_session.cookies.get.return_value = ""
        ok_response = MagicMock()
        ok_response.status_code = 201
        fail_response = MagicMock()
        fail_response.status_code = 500
        fail_response.text = "Internal Server Error"
        mock_session.post.side_effect = [ok_response, fail_response]

        client = LabelStudioClient(session=mock_session)
        ok, errors = client.push_predictions({
            1: [{"score": 0.9}],
            2: [{"score": 0.5}],
        })
        assert ok == 1
        assert errors == 1

    def test_submit_annotation_success(self) -> None:
        mock_session = MagicMock()
        mock_session.cookies.get.return_value = ""
        response = MagicMock()
        response.status_code = 201
        mock_session.post.return_value = response

        client = LabelStudioClient(session=mock_session)
        assert client.submit_annotation(1, [{"value": {}}]) is True

    def test_submit_annotation_failure(self) -> None:
        mock_session = MagicMock()
        mock_session.cookies.get.return_value = ""
        response = MagicMock()
        response.status_code = 403
        mock_session.post.return_value = response

        client = LabelStudioClient(session=mock_session)
        assert client.submit_annotation(1, []) is False

    def test_enable_show_predictions(self) -> None:
        mock_session = MagicMock()
        mock_session.cookies.get.return_value = ""
        response = MagicMock()
        response.status_code = 200
        mock_session.patch.return_value = response

        client = LabelStudioClient(session=mock_session)
        assert client.enable_show_predictions() is True

    def test_fetch_task_predictions_success(self) -> None:
        mock_session = MagicMock()
        mock_session.cookies.get.return_value = ""
        response = MagicMock()
        response.status_code = 200
        response.json.return_value = {"predictions": [{"result": []}]}
        mock_session.get.return_value = response

        client = LabelStudioClient(session=mock_session)
        preds = client.fetch_task_predictions(42)
        assert preds == [{"result": []}]

    def test_fetch_task_predictions_failure(self) -> None:
        mock_session = MagicMock()
        mock_session.cookies.get.return_value = ""
        response = MagicMock()
        response.status_code = 404
        mock_session.get.return_value = response

        client = LabelStudioClient(session=mock_session)
        preds = client.fetch_task_predictions(999)
        assert preds == []


class TestNoDuplicateAuthLogic:
    """Verify the scripts no longer contain inline auth implementations."""

    def test_preannotate_uses_client(self) -> None:
        import inspect
        import scripts.preannotate as mod
        source = inspect.getsource(mod)
        assert "def get_authenticated_session" not in source
        assert "def _api_headers" not in source

    def test_export_uses_client(self) -> None:
        import inspect
        import scripts.export_yolo_dataset as mod
        source = inspect.getsource(mod)
        assert "def get_authenticated_session" not in source
        assert "def _api_headers" not in source

    def test_auto_submit_uses_client(self) -> None:
        import inspect
        import scripts.auto_submit_top500 as mod
        source = inspect.getsource(mod)
        assert "def get_authenticated_session" not in source
        assert "def _api_headers" not in source

    def test_setup_uses_client(self) -> None:
        import inspect
        import scripts._setup_label_studio as mod
        source = inspect.getsource(mod)
        assert "def get_session" not in source
        assert "def _api_headers" not in source
