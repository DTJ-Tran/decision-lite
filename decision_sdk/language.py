"""Language identification stage using MediaPipe `LanguageDetector`.

Implements FR-1.2, FR-1.3: detection runs before translation. Translation is
skipped only when the detector reports ``en`` above a confidence threshold
(default 0.9). Short inputs, mixed text, unknown codes and every non-``en`` code
(including romanised variants such as ``hi-Latn``) are translated.
"""

from __future__ import annotations

from dataclasses import dataclass

from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.text import (
    LanguageDetector,
    LanguageDetectorOptions,
)

from .exceptions import DetectionError, ModelError


@dataclass(frozen=True)
class LanguageDetection:
    """Result of language identification.

    Attributes:
        language_code: Top detected language code.
        probability: Confidence of the top detection.
        is_english: Whether English is above the threshold.
    """

    language_code: str
    probability: float
    is_english: bool


class LanguageDetectorStage:
    """Wraps a MediaPipe LanguageDetector instance behind a per-instance lock."""

    def __init__(
        self,
        model_path: str,
        threshold: float = 0.9,
        backend: str = "auto",
        delegate=None,
    ) -> None:
        self._model_path = model_path
        self._threshold = float(threshold)
        self._backend = backend
        self._delegate = delegate
        self._detector: LanguageDetector | None = None
        self._lock = None  # set by the SDK concurrency layer

    def _ensure_loaded(self) -> None:
        if self._detector is not None:
            return
        try:
            base_options = BaseOptions(
                model_asset_path=self._model_path,
                delegate=self._delegate,
            )
            options = LanguageDetectorOptions(base_options=base_options)
            self._detector = LanguageDetector.create_from_options(options)
        except Exception as exc:  # noqa: BLE001 - model loading can fail in many ways
            raise ModelError(f"language detector model failed to load: {exc}") from exc

    def detect(self, text: str) -> LanguageDetection:
        """Identify the language of ``text``.

        Raises :class:`DetectionError` on detection failure.
        """
        if not text or not text.strip():
            # Empty input cannot be identified; treat as non-English so it gets
            # translated (which is a no-op on empty text anyway).
            return LanguageDetection(language_code="und", probability=0.0, is_english=False)
        self._ensure_loaded()
        assert self._detector is not None
        try:
            result = self._detector.detect(text)
        except Exception as exc:  # noqa: BLE001
            raise DetectionError(f"language identification failed: {exc}") from exc

        languages = getattr(result, "languages", None) or getattr(
            result, "detections", None
        ) or []
        if not languages:
            return LanguageDetection(language_code="und", probability=0.0, is_english=False)

        top = languages[0]
        code = top.language_code
        prob = float(top.probability)
        is_english = (code == "en") and (prob >= self._threshold)
        return LanguageDetection(language_code=code, probability=prob, is_english=is_english)

    def close(self) -> None:
        if self._detector is not None:
            self._detector.close()
            self._detector = None
