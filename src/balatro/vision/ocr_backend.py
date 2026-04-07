"""OCR recognition backends for the vision pipeline.

Provides a ``OCRBackend`` protocol with two implementations:

* **PaddleBackend** — wraps PaddleOCR (heavyweight, full detection +
  recognition pipeline).  Used as a legacy fallback.
* **OnnxBackend** — uses ONNX Runtime to run a converted PaddleOCR v4
  recognition model directly.  Since screen regions are known a-priori,
  text *detection* is skipped entirely; only the recognition model is
  executed.  This yields a ~10–15× speedup on CPU hardware and
  eliminates the PaddlePaddle dependency at runtime.

Both backends expose a single ``recognize_batch()`` method that accepts
a list of pre-cropped BGR images and returns the recognised text for
each.  Batching all regions into one inference call avoids the overhead
of spinning up the engine once per region per frame (see
AUDIT_REMEDIATION_GUIDE.md § "Vision Pipeline and OCR Latency").

By default, backends raise ``RuntimeError`` if the underlying engine
fails to initialise.  Pass ``allow_fallback=True`` (or use
``create_backend(allow_fallback=True)``) to revert to silent fallback
for CI / unit-test environments.  See AUDIT_REMEDIATION_GUIDE.md
§ "Silent Failures and Fault Tolerance".
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Default location for ONNX model artefacts, relative to project root.
_DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[3] / "models" / "ocr"

# PaddleOCR v4 English recognition character dictionary.
# Index 0 is reserved for the CTC blank token.
_EN_CHAR_DICT: list[str] = list(
    "0123456789"
    "abcdefghijklmnopqrstuvwxyz"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ "
)

_REC_INPUT_HEIGHT: int = 48


# -------------------------------------------------------------------
# Protocol
# -------------------------------------------------------------------


@runtime_checkable
class OCRBackend(Protocol):
    """Minimal interface for a text-recognition backend."""

    @property
    def is_available(self) -> bool:
        """Whether the backend is initialised and ready for inference."""
        ...

    def recognize_batch(
        self, crops: list[np.ndarray],
    ) -> list[str | None]:
        """Recognise text in a batch of BGR image crops.

        Returns one string per crop, or ``None`` when recognition
        fails or yields no text.
        """
        ...


# -------------------------------------------------------------------
# Paddle backend (legacy)
# -------------------------------------------------------------------


class PaddleBackend:
    """Legacy backend wrapping PaddleOCR.

    Parameters
    ----------
    allow_fallback:
        When ``False`` (the default), a missing PaddlePaddle install or
        engine failure raises ``RuntimeError``.  Set to ``True`` for
        test / CI environments.
    """

    def __init__(self, *, allow_fallback: bool = False) -> None:
        self._ocr: Any = None
        self._available: bool = False
        self._allow_fallback = allow_fallback
        self._init_engine()

    def _init_engine(self) -> None:
        try:
            import os

            os.environ.setdefault("FLAGS_use_mkldnn", "0")
            os.environ.setdefault(
                "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True",
            )
            from paddleocr import PaddleOCR

            self._ocr = PaddleOCR(
                lang="en",
                ocr_version="PP-OCRv4",
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
            )
            self._available = True
            logger.info("PaddleBackend initialised successfully")
        except Exception as exc:
            msg = (
                f"PaddleOCR not available: {exc}. "
                "Pass allow_fallback=True to suppress this error."
            )
            if not self._allow_fallback:
                raise RuntimeError(msg) from exc
            logger.debug(msg + " PaddleBackend disabled.")

    @property
    def is_available(self) -> bool:
        return self._available

    def recognize_batch(
        self, crops: list[np.ndarray],
    ) -> list[str | None]:
        """Run PaddleOCR sequentially on each crop.

        PaddleOCR's high-level API does not support true batch
        inference of numpy arrays; each crop is processed
        individually.  Use ``OnnxBackend`` for genuine batching.
        """
        if not self._available or self._ocr is None:
            return [None] * len(crops)

        results: list[str | None] = []
        for crop in crops:
            text = self._recognize_single(crop)
            results.append(text)
        return results

    def _recognize_single(self, crop: np.ndarray) -> str | None:
        """Run PaddleOCR on a single crop and extract text."""
        if crop.size == 0:
            return None
        result = self._ocr.ocr(crop)
        return self._extract_text(result)

    @staticmethod
    def _extract_text(result: Any) -> str | None:
        """Parse PaddleOCR's nested result structure into a string."""
        if not result:
            return None
        texts: list[str] = []
        for item in result:
            if isinstance(item, dict):
                rec = item.get("rec_texts", [])
                texts.extend(str(t) for t in rec)
            elif isinstance(item, (list, tuple)):
                if not item:
                    continue
                for line in item:
                    if isinstance(line, (list, tuple)) and len(line) >= 2:
                        text_part = line[1]
                        if isinstance(text_part, (list, tuple)) and len(text_part) >= 1:
                            texts.append(str(text_part[0]))
                        elif isinstance(text_part, str):
                            texts.append(text_part)
        return " ".join(texts) if texts else None


# -------------------------------------------------------------------
# ONNX Runtime backend
# -------------------------------------------------------------------


def _preprocess_crop(
    crop: np.ndarray,
    target_height: int = _REC_INPUT_HEIGHT,
) -> np.ndarray:
    """Resize, normalise, and transpose a single BGR crop for the
    recognition model.

    Returns a float32 CHW array normalised to [-1, 1].
    """
    h, w = crop.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((3, target_height, 1), dtype=np.float32)

    ratio = target_height / h
    target_width = max(int(w * ratio), 1)
    resized = cv2.resize(crop, (target_width, target_height))

    if resized.ndim == 2:
        resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)

    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    normalised = (rgb.astype(np.float32) / 255.0 - 0.5) / 0.5
    return normalised.transpose(2, 0, 1)  # HWC → CHW


def _build_batch(
    crops: list[np.ndarray],
    target_height: int = _REC_INPUT_HEIGHT,
) -> np.ndarray:
    """Preprocess and pad crops into a single [N, 3, H, W] batch."""
    processed = [_preprocess_crop(c, target_height) for c in crops]
    max_width = max(p.shape[2] for p in processed) if processed else 1
    batch = np.zeros(
        (len(processed), 3, target_height, max_width), dtype=np.float32,
    )
    for i, p in enumerate(processed):
        batch[i, :, :, : p.shape[2]] = p
    return batch


def _ctc_greedy_decode(
    logits: np.ndarray,
    char_dict: list[str],
) -> str:
    """CTC greedy decoding: argmax → remove blanks and duplicates."""
    indices = logits.argmax(axis=-1)
    chars: list[str] = []
    prev = -1
    for idx in indices:
        if idx != 0 and idx != prev:
            dict_idx = int(idx) - 1
            if 0 <= dict_idx < len(char_dict):
                chars.append(char_dict[dict_idx])
        prev = int(idx)
    return "".join(chars)


class OnnxBackend:
    """ONNX Runtime recognition-only backend.

    Loads a converted PaddleOCR v4 recognition model in ONNX format
    and runs batched inference via ``onnxruntime.InferenceSession``.

    Model artefacts are expected at::

        models/ocr/
          en_PP-OCRv4_rec.onnx   # recognition model
          en_dict.txt             # character dictionary (optional)

    Parameters
    ----------
    model_path:
        Explicit path to the ``.onnx`` recognition model.
    dict_path:
        Explicit path to the character dictionary text file.
    providers:
        ONNX Runtime execution providers.
    allow_fallback:
        When ``False`` (the default), a missing model or runtime
        failure raises ``RuntimeError``.  Set to ``True`` for
        test / CI environments.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        dict_path: str | Path | None = None,
        *,
        providers: list[str] | None = None,
        allow_fallback: bool = False,
    ) -> None:
        self._session: Any = None
        self._input_name: str = ""
        self._char_dict: list[str] = _EN_CHAR_DICT
        self._available: bool = False
        self._allow_fallback = allow_fallback
        self._init_engine(model_path, dict_path, providers)

    def _init_engine(
        self,
        model_path: str | Path | None,
        dict_path: str | Path | None,
        providers: list[str] | None,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError:
            msg = (
                "onnxruntime not installed. "
                "Pass allow_fallback=True to suppress this error."
            )
            if not self._allow_fallback:
                raise RuntimeError(msg)
            logger.debug(msg + " OnnxBackend disabled.")
            return

        resolved_model = self._resolve_model_path(model_path)
        if resolved_model is None:
            msg = (
                "ONNX recognition model not found. "
                "Pass allow_fallback=True to suppress this error."
            )
            if not self._allow_fallback:
                raise RuntimeError(msg)
            logger.debug(msg + " OnnxBackend disabled.")
            return

        try:
            if providers is None:
                providers = ort.get_available_providers()
            self._session = ort.InferenceSession(
                str(resolved_model), providers=providers,
            )
            self._input_name = self._session.get_inputs()[0].name

            resolved_dict = self._resolve_dict_path(dict_path, resolved_model)
            if resolved_dict is not None:
                self._char_dict = self._load_dict(resolved_dict)

            self._available = True
            logger.info(
                "OnnxBackend initialised (model=%s, chars=%d)",
                resolved_model.name,
                len(self._char_dict),
            )
        except Exception as exc:
            msg = (
                f"Failed to load ONNX model: {exc}. "
                "Pass allow_fallback=True to suppress this error."
            )
            if not self._allow_fallback:
                raise RuntimeError(msg) from exc
            logger.warning(msg + " OnnxBackend disabled.")

    @staticmethod
    def _resolve_model_path(path: str | Path | None) -> Path | None:
        if path is not None:
            p = Path(path)
            return p if p.is_file() else None
        candidate = _DEFAULT_MODEL_DIR / "en_PP-OCRv4_rec.onnx"
        return candidate if candidate.is_file() else None

    @staticmethod
    def _resolve_dict_path(
        path: str | Path | None,
        model_path: Path,
    ) -> Path | None:
        if path is not None:
            p = Path(path)
            return p if p.is_file() else None
        candidate = model_path.parent / "en_dict.txt"
        return candidate if candidate.is_file() else None

    @staticmethod
    def _load_dict(path: Path) -> list[str]:
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        return [line.strip() for line in lines if line.strip()]

    @property
    def is_available(self) -> bool:
        return self._available

    def recognize_batch(
        self, crops: list[np.ndarray],
    ) -> list[str | None]:
        """Run batched recognition inference on a list of BGR crops."""
        if not self._available or not crops:
            return [None] * len(crops)

        batch = _build_batch(crops)
        try:
            outputs = self._session.run(None, {self._input_name: batch})
        except Exception:
            logger.warning("ONNX inference failed", exc_info=True)
            return [None] * len(crops)

        logits = outputs[0]  # shape: [N, seq_len, num_classes]
        results: list[str | None] = []
        for i in range(logits.shape[0]):
            text = _ctc_greedy_decode(logits[i], self._char_dict)
            results.append(text if text else None)
        return results


# -------------------------------------------------------------------
# Factory
# -------------------------------------------------------------------


def create_backend(
    prefer: str = "onnx",
    *,
    model_path: str | Path | None = None,
    dict_path: str | Path | None = None,
    allow_fallback: bool = False,
) -> OCRBackend:
    """Create the best available OCR backend.

    Parameters
    ----------
    prefer:
        ``"onnx"`` (default) tries OnnxBackend first, falls back to
        PaddleBackend.  ``"paddle"`` skips the ONNX attempt.
    model_path:
        Explicit path to the ONNX recognition model.
    dict_path:
        Explicit path to the character dictionary text file.
    allow_fallback:
        When ``False`` (the default), raises ``RuntimeError`` if no
        backend can be initialised.  Set to ``True`` for test / CI
        environments where OCR models are intentionally absent.

    Returns
    -------
    OCRBackend
        The first backend that reports ``is_available == True``.

    Raises
    ------
    RuntimeError
        If no backend is available and ``allow_fallback`` is ``False``.
    """
    if prefer == "onnx":
        onnx = OnnxBackend(
            model_path=model_path,
            dict_path=dict_path,
            allow_fallback=True,
        )
        if onnx.is_available:
            return onnx
        logger.info("OnnxBackend unavailable — trying PaddleBackend")

    paddle = PaddleBackend(allow_fallback=True)
    if paddle.is_available:
        return paddle

    msg = (
        "No OCR backend available — all reads will return None. "
        "Pass allow_fallback=True to suppress this error."
    )
    if not allow_fallback:
        raise RuntimeError(msg)
    logger.warning(msg)
    return paddle
