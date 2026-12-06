"""Result types returned by :class:`decision_sdk.sdk.DecisionLite`.

Each decision kind maps to a result class with the fixed fields the spec
requires (see `FR-3.2`–`FR-3.4`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ChoiceResult:
    """Outcome of a **Choice decision**.

    Attributes:
        selected_key: The developer's label key that won.
        probabilities: Probability per label key (developer's labels).
        prediction_set: Labels that remain plausible (MediaPipe `prediction_set`).
        confidence: Confidence of the selected label.
        uncertain: True when the **Other label** won.
    """

    selected_key: str
    probabilities: dict[str, float]
    prediction_set: list[str] = field(default_factory=list)
    confidence: float = 0.0
    uncertain: bool = False

    @classmethod
    def from_library(cls, result: Any, uncertain: bool = False) -> "ChoiceResult":
        return cls(
            selected_key=result.selected_key,
            probabilities=dict(result.probabilities),
            prediction_set=list(getattr(result, "prediction_set", []) or []),
            confidence=float(getattr(result, "confidence", 0.0) or 0.0),
            uncertain=uncertain,
        )


@dataclass
class BinaryResult:
    """Outcome of a **Binary decision**.

    Binary decisions have no uncertainty signal (see `FR-4.2`).
    """

    value: bool
    probability_true: float
    confidence: float = 0.0

    @classmethod
    def from_library(cls, result: Any) -> "BinaryResult":
        return cls(
            value=bool(result.value),
            probability_true=float(result.probability_true),
            confidence=float(getattr(result, "confidence", 0.0) or 0.0),
        )


@dataclass
class ScoreResult:
    """Outcome of a **Scoring decision**.

    Attributes:
        selected_key: The developer's rubric level text that won.
        expected_score: The expected (mean) score.
        probabilities: Probability keyed by rubric level text.
        confidence: Confidence of the selected level.
        entropy: Normalised Shannon entropy (0 to 1).
        uncertain: True when entropy exceeds Max entropy.
    """

    selected_key: str
    expected_score: float
    probabilities: dict[str, float]
    confidence: float = 0.0
    entropy: float = 0.0
    uncertain: bool = False

    @classmethod
    def from_library(
        cls,
        result: Any,
        level_texts: list[str],
        uncertain: bool = False,
    ) -> "ScoreResult":
        probs = list(getattr(result, "probabilities", []) or [])
        probabilities = {level_texts[i]: float(p) for i, p in enumerate(probs)}
        # MediaPipe may report selected_key as an index string; derive the
        # developer's level text from the max-probability level (FR-3.4).
        if level_texts and probs:
            selected_key = level_texts[int(max(range(len(probs)), key=lambda i: probs[i]))]
        else:
            selected_key = getattr(result, "selected_key", "") or ""
        return cls(
            selected_key=selected_key,
            expected_score=float(result.expected_score),
            probabilities=probabilities,
            confidence=float(getattr(result, "confidence", 0.0) or 0.0),
            entropy=0.0,
            uncertain=uncertain,
        )


@dataclass
class DecisionOutput:
    """Aggregate output of a single :meth:`DecisionLite.decide` call.

    Attributes:
        decision_name: Name of the decision as in the config.
        kind: One of ``"binary"``, ``"choice"``, ``"score"``.
        result: The typed result object.
        error: Non-``None`` when this decision failed; the decision is skipped
            and its error is reported in ``result.errors``.
    """

    decision_name: str
    kind: str
    result: ChoiceResult | BinaryResult | ScoreResult | None = None
    error: str | None = None


@dataclass
class DecideResult:
    """Aggregate output of :meth:`DecisionLite.decide`.

    Attributes:
        intermediate_english: The translated text, or ``None`` unless debug is
            on.
        decisions: Mapping of decision name to :class:`DecisionOutput`.
        trace_metadata: Always-on trace metadata (FR-10.2): decision kind,
            model names and hashes, backend used, per-stage latency, language
            detected and the skip-or-translate verdict, cache hit or miss,
            ``entropy_calibrated``, pool wait time, config version, errors.
    """

    intermediate_english: str | None
    decisions: dict[str, DecisionOutput] = field(default_factory=dict)
    trace_metadata: dict = field(default_factory=dict)

    @property
    def errors(self) -> dict[str, str]:
        return {name: out.error for name, out in self.decisions.items() if out.error}

    def __getitem__(self, decision_name: str) -> DecisionOutput:
        return self.decisions[decision_name]
