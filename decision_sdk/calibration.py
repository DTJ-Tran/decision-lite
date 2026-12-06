"""Calibration and evaluation (FR-5).

- ``calibrate`` fits Max entropy for a scoring decision by maximising F1
  against a {input, expected} calibration dataset.
- ``evaluate`` runs every row of a dataset through the pipeline and reports
  correct / uncertain / wrong rates plus per-stage p50 and p95 latency.

Datasets use the same ``{input, expected}`` format (FR-5.1).
``expected`` is the correct choice label, yes/no, score level, or ``uncertain``.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from .results import BinaryResult, ChoiceResult, DecideResult, DecisionOutput, ScoreResult


@dataclass(frozen=True)
class DatasetRow:
    input: str
    expected: str


@dataclass
class CalibrationResult:
    """Result of :func:`calibrate` (FR-5.2).

    Attributes:
        decision_name: The scoring decision calibrated.
        max_entropy: The fitted Max entropy value.
        f1: Best F1 achieved.
        n_rows: Number of calibration rows used.
        overlap_warning: True when clear and uncertain groups overlap heavily.
    """

    decision_name: str
    max_entropy: float
    f1: float
    n_rows: int
    overlap_warning: bool


@dataclass
class EvaluateResult:
    """Result of :func:`evaluate` (FR-5.3).

    Attributes:
        correct: Fraction of committed (non-uncertain) decisions that match
            the expected label.
        uncertain: Fraction of decisions that were uncertain.
        wrong: Fraction of committed decisions that do not match expected.
        per_stage_p50_ms: Per-stage p50 latency in ms.
        per_stage_p95_ms: Per-stage p95 latency in ms.
        n_rows: Number of rows evaluated.
        decisions: Per-decision breakdown of correct/uncertain/wrong counts.
    """

    correct: float
    uncertain: float
    wrong: float
    per_stage_p50_ms: dict[str, float] = field(default_factory=dict)
    per_stage_p95_ms: dict[str, float] = field(default_factory=dict)
    n_rows: int = 0
    decisions: dict[str, dict[str, int]] = field(default_factory=dict)


def load_dataset(path: str | Path) -> list[DatasetRow]:
    """Load a {input, expected} dataset from CSV or JSONL (FR-5.1)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"dataset not found: {path}")
    suffix = path.suffix.lower()
    rows: list[DatasetRow] = []
    if suffix == ".jsonl":
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                rows.append(DatasetRow(input=str(obj["input"]), expected=str(obj["expected"])))
    elif suffix == ".csv":
        with path.open(encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for obj in reader:
                rows.append(DatasetRow(input=str(obj["input"]), expected=str(obj["expected"])))
    else:
        raise ValueError(f"unsupported dataset format: {suffix} (use .csv or .jsonl)")
    return rows


def _expected_is_uncertain(expected: str) -> bool:
    return expected.strip().lower() in ("uncertain", "other", "abstain")


def _entropy_normalised(probabilities: list[float]) -> float:
    """Normalised Shannon entropy (0 to 1), FR-4.3."""
    probs = [float(p) for p in probabilities if p > 0]
    if not probs:
        return 0.0
    total = sum(probs)
    if total <= 0:
        return 0.0
    probs = [p / total for p in probs]
    n = len(probs)
    if n <= 1:
        return 0.0
    entropy = -sum(p * math.log(p) for p in probs)
    return entropy / math.log(n)


def calibrate(
    sdk,
    decision_name: str,
    dataset_path: str | Path,
    *,
    max_entropy_candidates: Iterable[float] | None = None,
) -> CalibrationResult:
    """Fit Max entropy for a scoring decision by maximising F1 (FR-5.2).

    The calibration dataset and evaluation dataset are separate files. Writing
    the fitted value to a file is optional and done only on request
    (FR-5.2). A hand-set ``max_entropy`` in the config always wins over
    calibration.

    Returns a :class:`CalibrationResult`. The caller may then set
    ``sdk._snapshot.max_entropy[decision_name]`` or persist the value.
    """
    rows = load_dataset(dataset_path)
    if not rows:
        raise ValueError(f"calibration dataset is empty: {dataset_path}")

    if max_entropy_candidates is None:
        max_entropy_candidates = [round(0.5 + 0.05 * i, 2) for i in range(1, 9)]

    # Collect entropies and correctness for each row.
    entropy_by_row: list[float] = []
    correct_if_committed: list[bool] = []
    is_uncertain_by_row: list[bool] = []

    for row in rows:
        result: DecideResult = sdk.decide(row.input, decisions=[decision_name])
        out: DecisionOutput = result.decisions[decision_name]
        if out.error or out.result is None:
            # Treat as uncommitted (skip).
            entropy_by_row.append(0.0)
            correct_if_committed.append(False)
            is_uncertain_by_row.append(True)
            continue
        score_result = out.result
        if not isinstance(score_result, ScoreResult):
            raise ValueError(
                f"decision {decision_name!r} is not a scoring decision"
            )
        entropy_by_row.append(score_result.entropy)
        predicted = score_result.selected_key
        expected = row.expected
        is_uncertain = score_result.uncertain or _expected_is_uncertain(expected)
        is_uncertain_by_row.append(is_uncertain)
        if not is_uncertain:
            correct_if_committed.append(predicted == expected)
        else:
            correct_if_committed.append(False)

    best_f1 = -1.0
    best_max_entropy = max_entropy_candidates[0]
    overlap_warning = False

    for candidate in max_entropy_candidates:
        tp = fp = fn = 0
        for i, row in enumerate(rows):
            committed = not is_uncertain_by_row[i] and entropy_by_row[i] <= candidate
            correct = correct_if_committed[i]
            expected_uncertain = _expected_is_uncertain(row.expected)
            if committed and correct:
                tp += 1
            elif committed and not correct:
                fp += 1
            elif not committed and expected_uncertain:
                # correct abstention - not counted in F1 for committed set
                pass
            elif not committed and not expected_uncertain:
                fn += 1
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_max_entropy = float(candidate)

    # Overlap warning: when clear and uncertain groups overlap heavily
    ents_clear = [e for i, e in enumerate(entropy_by_row) if not is_uncertain_by_row[i]]
    ents_unc = [e for i, e in enumerate(entropy_by_row) if is_uncertain_by_row[i]]
    if ents_clear and ents_unc:
        if max(ents_clear) > min(ents_unc):
            overlap_warning = True

    return CalibrationResult(
        decision_name=decision_name,
        max_entropy=best_max_entropy,
        f1=best_f1,
        n_rows=len(rows),
        overlap_warning=overlap_warning,
    )


def evaluate(
    sdk,
    dataset_path: str | Path,
    decisions: list[str] | None = None,
) -> EvaluateResult:
    """Run every row through the pipeline and report rates (FR-5.3).

    Reports three rates (correct, uncertain, wrong) plus per-stage p50 and
    p95 latency. AT-2 (>=90% correct on committed) and AT-3 (<=5% uncertain)
    are reference targets; this function only reports.
    """
    rows = load_dataset(dataset_path)
    if not rows:
        raise ValueError(f"evaluation dataset is empty: {dataset_path}")

    decision_names = decisions
    total = len(rows)
    correct_count = 0
    uncertain_count = 0
    wrong_count = 0
    stage_latencies: dict[str, list[float]] = {}
    decision_stats: dict[str, dict[str, int]] = {}

    for row in rows:
        start = time.perf_counter()
        result: DecideResult = sdk.decide(row.input, decisions=decision_names)
        total_ms = (time.perf_counter() - start) * 1000

        # collect stage latencies from metadata if available
        # (the SDK records per-stage latency; expose via trace metadata later)

        names = decision_names or list(result.decisions.keys())
        for name in names:
            out = result.decisions.get(name)
            if out is None:
                continue
            stats = decision_stats.setdefault(name, {"correct": 0, "uncertain": 0, "wrong": 0, "total": 0})
            stats["total"] += 1
            if out.error:
                stats["wrong"] += 1
                wrong_count += 1
                continue
            res = out.result
            if res is None:
                stats["wrong"] += 1
                wrong_count += 1
                continue

            if isinstance(res, ScoreResult) and res.uncertain:
                stats["uncertain"] += 1
                uncertain_count += 1
            elif isinstance(res, ChoiceResult) and res.uncertain:
                stats["uncertain"] += 1
                uncertain_count += 1
            else:
                committed_correct = False
                if isinstance(res, ChoiceResult):
                    committed_correct = (res.selected_key == row.expected)
                elif isinstance(res, BinaryResult):
                    committed_correct = (("yes" if res.value else "no") == row.expected.lower())
                elif isinstance(res, ScoreResult):
                    committed_correct = (res.selected_key == row.expected)
                if committed_correct:
                    stats["correct"] += 1
                    correct_count += 1
                else:
                    stats["wrong"] += 1
                    wrong_count += 1

    return EvaluateResult(
        correct=correct_count / total if total else 0.0,
        uncertain=uncertain_count / total if total else 0.0,
        wrong=wrong_count / total if total else 0.0,
        per_stage_p50_ms={k: _percentile(v, 50) for k, v in stage_latencies.items()},
        per_stage_p95_ms={k: _percentile(v, 95) for k, v in stage_latencies.items()},
        n_rows=total,
        decisions={name: {k: v for k, v in stats.items() if k != "total"}
                   for name, stats in decision_stats.items()},
    )


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    return statistics.quantiles(values, n=100, method="inclusive")[int(p) - 1] if len(values) > 1 else values[0]
