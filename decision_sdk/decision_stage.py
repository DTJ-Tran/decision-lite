"""Decision-making stage using the MediaPipe Decision Maker.

Implements FR-1.1 (binary / choice / scoring decisions), FR-2.2–FR-2.4
(decision fields), FR-3.2–FR-3.4 (result fields), FR-4.1–FR-4.3 (uncertainty)
and FR-7.1 (model selection per decision).

Each decision entry is converted into a MediaPipe question object and evaluated
against the (translated) input text.
"""

from __future__ import annotations

from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.decision import (
    BooleanQuestion,
    ChoiceQuestion,
    DecisionMaker,
    DecisionMakerOptions,
    ScoreQuestion,
)

from .exceptions import DecisionLiteError, ModelError


class DecisionStage:
    """Wraps a MediaPipe DecisionMaker and evaluates decisions built from config.

    Evaluation methods return the raw MediaPipe result objects; the SDK layer
    wraps them into the typed :mod:`decision_sdk.results` classes.
    """

    def __init__(self, model_path: str, backend: str = "auto", delegate=None) -> None:
        self._model_path = model_path
        self._backend = backend
        self._delegate = delegate
        self._maker: DecisionMaker | None = None

    def _ensure_loaded(self) -> None:
        if self._maker is not None:
            return
        try:
            base_options = BaseOptions(
                model_asset_path=self._model_path,
                delegate=self._delegate,
            )
            options = DecisionMakerOptions(base_options=base_options)
            self._maker = DecisionMaker.create_from_options(options)
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"decision model failed to load ({self._model_path}): {exc}") from exc

    # ------------------------------------------------------------------ build questions
    def build_boolean(self, condition: str, threshold: float = 0.5,
                      temperature: float = 0.0, normalize_prior: bool = False) -> BooleanQuestion:
        return BooleanQuestion(
            condition=condition,
            threshold=threshold,
            temperature=temperature,
            normalize_prior=normalize_prior,
        )

    def build_choice(self, criteria: dict[str, str],
                     instructions: str = "",
                     scoring_mode: int = 0,
                     temperature: float = 0.0,
                     normalize_prior: bool = False) -> ChoiceQuestion:
        return ChoiceQuestion(
            criteria=criteria,
            instructions=instructions,
            scoring_mode=scoring_mode,
            temperature=temperature,
            normalize_prior=normalize_prior,
        )

    def build_score(self, rubric: list[str],
                    instructions: str = "",
                    temperature: float = 0.0) -> ScoreQuestion:
        return ScoreQuestion(
            rubric=rubric,
            temperature=temperature,
            instructions=instructions,
        )

    # ---------------------------------------------------------------- evaluation
    def evaluate_boolean(self, text: str, question: BooleanQuestion):
        self._ensure_loaded()
        assert self._maker is not None
        try:
            return self._maker.evaluate_boolean(text, question)
        except Exception as exc:  # noqa: BLE001
            raise DecisionLiteError(f"boolean decision failed: {exc}") from exc

    def evaluate_choice(self, text: str, question: ChoiceQuestion):
        self._ensure_loaded()
        assert self._maker is not None
        try:
            return self._maker.evaluate_choice(text, question)
        except Exception as exc:  # noqa: BLE001
            raise DecisionLiteError(f"choice decision failed: {exc}") from exc

    def evaluate_score(self, text: str, question: ScoreQuestion):
        self._ensure_loaded()
        assert self._maker is not None
        try:
            return self._maker.evaluate_score(text, question)
        except Exception as exc:  # noqa: BLE001
            raise DecisionLiteError(f"scoring decision failed: {exc}") from exc

    def evaluate_batch(self, text: str, questions: dict) -> dict:
        """Evaluate multiple questions against a single text in one batch call.

        Supports any mix of BooleanQuestion, ChoiceQuestion, and ScoreQuestion.
        Returns a dict mapping question name to the raw MediaPipe result object.
        """
        self._ensure_loaded()
        assert self._maker is not None
        try:
            results = self._maker.evaluate_batch([text], questions)
            return results[0] if results else {}
        except Exception as exc:  # noqa: BLE001
            raise DecisionLiteError(f"batch decision failed: {exc}") from exc

    def prewarm(self, questions: dict) -> None:
        """Cache each question's prompt prefix / option baselines up front.

        With ``normalize_prior`` this also computes the context-free baseline,
        so the first real request does not pay for it. ``questions`` maps a
        decision name to a Boolean/Choice/Score question.
        """
        if not questions:
            return
        self._ensure_loaded()
        assert self._maker is not None
        try:
            self._maker.prewarm_schema(questions)
        except Exception as exc:  # noqa: BLE001
            raise DecisionLiteError(f"prewarm failed: {exc}") from exc

    def close(self) -> None:
        if self._maker is not None:
            self._maker.close()
            self._maker = None
