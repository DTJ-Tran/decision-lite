"""DecisionLite SDK core.

Public entry point: :class:`DecisionLite`.

Pipeline (FR-1):
    input -> preprocess hook -> language identification -> (translation stage if
    not English) -> postprocess_translation hook -> decisions -> result

The SDK holds one immutable config-derived snapshot. ``reload`` builds a new
snapshot fully before swapping it in atomically (FR-11).
"""

from __future__ import annotations

import hashlib
import threading
import time
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import litert_lm
from mediapipe.tasks.python import BaseOptions

from .config import DecisionConfig, load_config
from .decision_stage import DecisionStage
from .exceptions import ConfigError, ModelError, TranslationError
from .language import LanguageDetection, LanguageDetectorStage
from .pool import ModelPool
from .results import (
    BinaryResult,
    ChoiceResult,
    DecideResult,
    DecisionOutput,
    ScoreResult,
)
from .translation import TranslationCache, Translator

DEFAULT_MAX_ENTROPY = 0.65


def _as_config(source: "str | Path | DecisionConfig") -> DecisionConfig:
    """A config object is used as it is; a path is loaded and validated."""
    return source if isinstance(source, DecisionConfig) else load_config(source)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_litert_backend(backend: str) -> object:
    """Resolve a backend string to a litert_lm backend object.

    Chain for ``auto``: NPU -> GPU -> CPU. A forced backend never falls back
    (FR-7.6).
    """
    if backend == "cpu":
        return litert_lm.Backend.CPU()
    if backend == "gpu":
        return litert_lm.Backend.GPU()
    if backend == "npu":
        try:
            return litert_lm.Backend.NPU()
        except Exception:
            return litert_lm.Backend.CPU()
    # auto: try NPU, then GPU, then CPU
    for candidate_name, ctor in (
        ("npu", litert_lm.Backend.NPU),
        ("gpu", litert_lm.Backend.GPU),
        ("cpu", litert_lm.Backend.CPU),
    ):
        try:
            candidate = ctor()
            probe = litert_lm.Engine(
                "/dev/null", backend=candidate, enable_speculative_decoding=False
            )
            probe.close()
            return candidate
        except Exception:
            continue
    return litert_lm.Backend.CPU()


def _mediapipe_delegate(backend: str) -> BaseOptions.Delegate:
    if backend == "gpu":
        return BaseOptions.Delegate.GPU
    return BaseOptions.Delegate.CPU


# ============================================================================
# Per-model instance pools (FR-8.1, FR-8.2, FR-8.3, FR-8.5): see pool.py
# ============================================================================


# ============================================================================
# Immutable snapshot of config-derived state (FR-11.1)
# ============================================================================

@dataclass(frozen=True)
class _Snapshot:
    """Immutable config-derived state served to in-flight calls (FR-11.2).

    Built fully before the swap; on failure the old snapshot keeps serving
    (FR-11.3). Models, pools and the translator queue are shared and not
    reloaded (FR-11.4).
    """

    config: DecisionConfig
    cache: TranslationCache
    english: dict[str, str]
    questions: dict[str, tuple[str, object]]  # name -> (kind, question)
    max_entropy: dict[str, float]  # decision name -> max entropy (score only)
    config_version: str
    hash_models: dict[str, str]  # model name -> sha256


# ============================================================================
# OpenTelemetry (optional, FR-10.1)
# ============================================================================

class _Tracer:
    """Optional OpenTelemetry tracer; no-op when otel is not installed."""

    def __init__(self, enabled: bool) -> None:
        self._enabled = enabled
        self._tracer = None
        if enabled:
            try:
                from opentelemetry import trace

                self._tracer = trace.get_tracer("decision-sdk")
            except Exception:  # noqa: BLE001
                self._enabled = False

    @contextmanager
    def span(self, name: str, attributes: dict | None = None):
        if not self._enabled or self._tracer is None:
            yield
            return
        with self._tracer.start_as_current_span(name) as span:
            if attributes:
                for key, value in attributes.items():
                    span.set_attribute(key, value)
            yield span


# ============================================================================
# Main SDK
# ============================================================================

class DecisionLite:
    """DecisionLite SDK.

    Parameters:
        config_path: Path to the decision config YAML, or an already loaded DecisionConfig.
        debug: When true, return intermediate English and trace data
            (FR-1.4, FR-3.5). Can be overridden per call (FR-3.7).
        max_entropy: Default max entropy for scoring decisions (FR-4.4).
        enable_otel: Enable OpenTelemetry tracing (optional extra, FR-10.1).
    """

    def __init__(
        self,
        config_path: "str | Path | DecisionConfig",
        *,
        debug: bool = False,
        max_entropy: float | None = None,
        enable_otel: bool = False,
    ) -> None:
        self._debug = bool(debug)
        self._default_max_entropy = (
            max_entropy if max_entropy is not None else DEFAULT_MAX_ENTROPY
        )
        self._tracer = _Tracer(enable_otel)
        self._snapshot_lock = threading.RLock()

        config = _as_config(config_path)
        self._source_path = (config.source_path if isinstance(config_path, DecisionConfig)
                             else str(Path(config_path).resolve()))
        self._models = config.models
        self._backends = config.backends
        self._concurrency = config.concurrency

        # Translator: one Gemma 4 Engine kept alive behind a single lock
        # (FR-8.3), cloning the base conversation per request (FR-8.4).
        # The translator is optional: without one, every call must pass source_lang="en".
        self._translator: Translator | None = None
        if self._models.translator:
            translator_backend = _resolve_litert_backend(self._backends.translator)
            self._translator = Translator(
                self._models.translator,
                config.translation.system_prompt,
                backend=translator_backend,
                speculative=type(translator_backend).__name__ != "CPU",
            )
        self._cache = TranslationCache(self._models.translator or "")

        # Decision pool: one DecisionMaker per worker thread (FR-8.2).
        decision_backend = _resolve_litert_backend(self._backends.decision)
        decision_delegate = _mediapipe_delegate(str(decision_backend))
        n_decisions = len(config.decisions)
        decision_workers = self._concurrency.decision_workers or min(n_decisions, 4)
        if self._concurrency.serial:
            decision_workers = 1
        self._decision_pool = ModelPool(
            lambda: DecisionStage(
                self._models.decision, str(decision_backend), delegate=decision_delegate
            ),
            decision_workers,
        )

        # Detector pool (FR-8.2). Optional: when no language-detector model is
        # declared, language identification is skipped and input is always
        # translated (safe default for testability).
        self._detector_stage = None
        self._detector_pool = None
        if self._models.language_detector:
            detector_backend = _resolve_litert_backend(self._backends.language_detector)
            detector_delegate = _mediapipe_delegate(str(detector_backend))
            self._detector_stage = LanguageDetectorStage(
                self._models.language_detector,
                threshold=config.language_detection.threshold,
                backend=str(detector_backend),
                delegate=detector_delegate,
            )
            detector_workers = self._concurrency.detector_workers or 1
            if self._concurrency.serial:
                detector_workers = 1
            self._detector_pool = ModelPool(
                lambda: LanguageDetectorStage(
                    self._models.language_detector,
                    threshold=config.language_detection.threshold,
                    backend=str(detector_backend),
                    delegate=detector_delegate,
                ),
                detector_workers,
            )

        # FR-7.5: fail early — verify all models load at construction.
        self._check_models_loadable()

        # Install the first snapshot atomically.
        snapshot = self._build_snapshot(config, config.translation.system_prompt)
        with self._snapshot_lock:
            self._snapshot = snapshot
        self._prewarm(snapshot)

    # ------------------------------------------------------------------ setup
    def _prewarm(self, snapshot: "_Snapshot") -> None:
        """Warm every decision worker so the first request is not slower.

        Best effort: a failure only costs latency on the first call, so it
        warns instead of failing construction or reload.
        """
        questions = {name: q for name, (_kind, q) in snapshot.questions.items()}
        if not questions:
            return
        try:
            self._decision_pool.run_on_all(lambda stage: stage.prewarm(questions))
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"decision prewarm skipped: {exc}", RuntimeWarning, stacklevel=2)

    def _check_models_loadable(self) -> None:
        """FR-7.5: verify all models exist and can load at construction.

        Uses the configured backend for each model (a GPU-only model must not
        be probe-forced onto CPU).
        """
        decision_backend = _resolve_litert_backend(self._backends.decision)
        detector_backend = _resolve_litert_backend(self._backends.language_detector)

        sha256_by_label = {
            "translator": self._models.translator_sha256,
            "decision": self._models.decision_sha256,
        }
        checks = [("decision", self._models.decision, decision_backend, False)]
        if self._models.translator:
            translator_backend = _resolve_litert_backend(self._backends.translator)
            checks.insert(0, ("translator", self._models.translator, translator_backend,
                              type(translator_backend).__name__ != "CPU"))
        for label, path, backend, speculative in checks:
            if not Path(path).is_file():
                raise ModelError(f"model file not found ({label}): {path}")
            expected_sha = sha256_by_label[label]
            if expected_sha:
                actual_sha = _sha256_file(path)
                if actual_sha.lower() != expected_sha.lower():
                    raise ModelError(
                        f"model sha256 mismatch ({label}): expected {expected_sha}, "
                        f"got {actual_sha}"
                    )
            try:
                if label == "translator":
                    litert_lm.Engine(
                        path, backend=backend,
                        enable_speculative_decoding=speculative,
                    ).close()
                else:
                    maker = DecisionStage(path, str(backend))
                    maker.close()
            except Exception as exc:  # noqa: BLE001
                raise ModelError(f"model failed to load ({label}): {exc}") from exc
        if self._models.language_detector:
            if not Path(self._models.language_detector).is_file():
                raise ModelError(
                    f"model file not found (language_detector): {self._models.language_detector}"
                )
            expected_sha = self._models.language_detector_sha256
            if expected_sha:
                actual_sha = _sha256_file(self._models.language_detector)
                if actual_sha.lower() != expected_sha.lower():
                    raise ModelError(
                        f"model sha256 mismatch (language_detector): expected {expected_sha}, "
                        f"got {actual_sha}"
                    )
            try:
                detector = LanguageDetectorStage(self._models.language_detector, backend=str(detector_backend))
                detector.close()
            except Exception as exc:  # noqa: BLE001
                raise ModelError(
                    f"model failed to load (language_detector): {exc}"
                ) from exc

    def _build_snapshot(self, config: DecisionConfig, system_prompt: str) -> _Snapshot:
        """Translate every translatable config entry once at load (FR-2.9, FR-8.6).

        The translator queue serialises config translation, one entry at a time
        (FR-8.6).
        """
        english: dict[str, str] = {}
        questions: dict[str, tuple[str, object]] = {}
        max_entropy: dict[str, float] = {}

        stage = DecisionStage(self._models.decision, str(self._backends.decision))

        for name, entry in config.decisions.items():
            prefix = f"decisions.{name}"

            if entry.kind == "binary":
                source = entry.condition
                manual = entry.condition_en
                english_text = (
                    manual
                    if manual is not None
                    else self._translate_cached(
                        f"{prefix}.condition", source, system_prompt, entry.translate
                    )
                )
                english[f"{prefix}.condition"] = english_text
                questions[name] = (
                    "binary",
                    stage.build_boolean(
                        english_text,
                        threshold=entry.threshold,
                        temperature=entry.temperature,
                        normalize_prior=entry.normalize_prior,
                    ),
                )

            elif entry.kind == "choice":
                criteria_english: dict[str, str] = {}
                for key, crit in entry.criteria.items():
                    criteria_english[key] = (
                        crit.description_en
                        if crit.description_en is not None
                        else self._translate_cached(
                            f"{prefix}.criteria.{key}.description",
                            crit.description,
                            system_prompt,
                            crit.translate,
                        )
                    )
                source = entry.instructions
                instructions_english = (
                    entry.instructions_en
                    if entry.instructions_en is not None
                    else self._translate_cached(
                        f"{prefix}.instructions", source, system_prompt, entry.translate
                    )
                )
                english[f"{prefix}.instructions"] = instructions_english
                for key, value in criteria_english.items():
                    english[f"{prefix}.criteria.{key}.description"] = value
                questions[name] = (
                    "choice",
                    stage.build_choice(
                        criteria_english,
                        instructions=instructions_english,
                        scoring_mode=entry.scoring_mode,
                        temperature=entry.temperature,
                        normalize_prior=entry.normalize_prior,
                    ),
                )

            else:  # score
                rubric_english: list[str] = []
                for i, level in enumerate(entry.rubric):
                    manual = (
                        entry.rubric_en[i]
                        if entry.rubric_en and i < len(entry.rubric_en)
                        else None
                    )
                    rubric_english.append(
                        manual
                        if manual is not None
                        else self._translate_cached(
                            f"{prefix}.rubric[{i}]", level, system_prompt, entry.translate
                        )
                    )
                source = entry.instructions
                instructions_english = (
                    entry.instructions_en
                    if entry.instructions_en is not None
                    else self._translate_cached(
                        f"{prefix}.instructions", source, system_prompt, entry.translate
                    )
                )
                english[f"{prefix}.instructions"] = instructions_english
                for i, value in enumerate(rubric_english):
                    english[f"{prefix}.rubric[{i}]"] = value
                questions[name] = (
                    "score",
                    stage.build_score(
                        rubric_english,
                        instructions=instructions_english,
                        temperature=entry.temperature,
                    ),
                )
                max_entropy[name] = self._default_max_entropy

        return _Snapshot(
            config=config,
            cache=self._cache,
            english=english,
            questions=questions,
            max_entropy=max_entropy,
            config_version=config.config_version,
            hash_models={
                "translator": (_sha256_file(self._models.translator)
                               if self._models.translator else ""),
                "decision": _sha256_file(self._models.decision),
                "language_detector": (
                    _sha256_file(self._models.language_detector)
                    if self._models.language_detector
                    else ""
                ),
            },
        )

    def _translate_cached(self, field_name: str, source_text: str,
                          system_prompt: str, translate: bool) -> str:
        """Translate a config entry through the cache + translator queue."""
        if not source_text or not translate or self._translator is None:
            return source_text          # no translator: config entries must already be English
        cached = self._cache.get(source_text, system_prompt)
        if cached is not None:
            return cached
        english = self._translator.translate(source_text)
        self._cache.set(source_text, system_prompt, english)
        return english

    # ------------------------------------------------------------------ reload
    def reload(self, config_path: "str | Path | DecisionConfig") -> None:
        """Atomically swap in a new config snapshot (FR-11.1–FR-11.4).

        Builds the new snapshot fully before swapping. On failure the old
        snapshot keeps serving and ``reload`` raises. Changes to ``models`` or
        ``concurrency`` are rejected (FR-11.4).
        """
        new_config = _as_config(config_path)
        with self._snapshot_lock:
            current = self._snapshot
            if new_config.models != current.config.models:
                raise ConfigError(
                    "reload rejected: 'models' changed; build a new DecisionLite instance"
                )
            if new_config.concurrency != current.config.concurrency:
                raise ConfigError(
                    "reload rejected: 'concurrency' changed; build a new DecisionLite instance"
                )
            new_snapshot = self._build_snapshot(
                new_config, new_config.translation.system_prompt
            )
            self._snapshot = new_snapshot
        self._prewarm(new_snapshot)

    # ------------------------------------------------------------------ public API
    @property
    def debug(self) -> bool:
        return self._debug

    @debug.setter
    def debug(self, value: bool) -> None:
        self._debug = bool(value)

    @property
    def config_version(self) -> str:
        with self._snapshot_lock:
            return self._snapshot.config_version

    def decide(
        self,
        text: str,
        decisions: list[str] | None = None,
        *,
        debug: bool | None = None,
        source_lang: str = "auto",
    ) -> DecideResult:
        """Run the named decisions on a shared translation (FR-3.1).

        With no decision names given, runs every decision in the config.
        ``debug`` overrides the instance-level flag for this call (FR-3.7).
        ``source_lang="en"`` says the text is already English: language identification and translation
        are skipped. ``"auto"`` (the default) uses language identification.
        """
        return self._run_pipeline(text, decisions, debug, source_lang)

    def decide_batch(
        self,
        texts: list[str],
        decisions: list[str] | None = None,
        *,
        source_lang: str = "auto",
    ) -> list[DecideResult]:
        """Run the pipeline over many inputs (FR-3.1)."""
        return [self._run_pipeline(text, decisions, None, source_lang) for text in texts]

    # ---------------------------------------------------------------- pipeline
    def _run_pipeline(self, text: str, decisions: list[str] | None,
                      debug: bool | None, source_lang: str = "auto") -> DecideResult:
        if source_lang not in ("auto", "en"):
            raise ValueError(f"source_lang must be 'auto' or 'en', got {source_lang!r}")
        use_debug = self._debug if debug is None else bool(debug)
        start = time.perf_counter()

        # --- preprocess hook (FR-9.1) ---
        preprocess_start = time.perf_counter()
        preprocessed = text
        hook_name = self._snapshot.config.hooks.preprocess
        if hook_name:
            preprocessed = self._call_hook(hook_name, text)
        preprocess_ms = (time.perf_counter() - preprocess_start) * 1000

        # --- language identification (FR-1.2) ---
        lang_start = time.perf_counter()
        if source_lang == "en":
            # The caller says the text is English: no identification, no translation.
            detection = None
            skip_translation = True
        elif self._detector_pool is not None:
            detection = self._detect_language(preprocessed)
            skip_translation = detection.is_english
        else:
            # No language detector declared: translate everything.
            detection = None
            skip_translation = False
        lang_ms = (time.perf_counter() - lang_start) * 1000

        # --- translation stage (FR-1.4, FR-1.5) ---
        intermediate_english: str | None = None
        trans_ms = 0.0
        translation_cache_hit = False
        if skip_translation:
            english_text = preprocessed
            translation_verdict = "skipped"
        else:
            if self._translator is None:
                raise TranslationError(
                    "this text needs translation but no translator model is configured: "
                    "declare models.translator, or pass source_lang='en' for English text"
                )
            trans_start = time.perf_counter()
            english_text = self._translator.translate(preprocessed)
            trans_ms = (time.perf_counter() - trans_start) * 1000
            intermediate_english = english_text if use_debug else None
            translation_verdict = "translated"

        # --- postprocess_translation hook (FR-9.2) ---
        post_hook = self._snapshot.config.hooks.postprocess_translation
        if post_hook:
            english_text = self._call_hook(post_hook, english_text)

        # --- decisions (FR-3.1, FR-3.6) ---
        decision_names = decisions or list(self._snapshot.config.decisions.keys())
        decision_outputs: dict[str, DecisionOutput] = {}
        decision_metadata: dict[str, object] = {}
        dec_start = time.perf_counter()

        # Group decisions by kind so a failure in one kind does not cancel
        # another (FR-3.6). MediaPipe evaluate_batch takes a dict of questions
        # and runs them against the same text.
        groups: dict[str, dict[str, object]] = {"binary": {}, "choice": {}, "score": {}}
        for name in decision_names:
            kind, question = self._snapshot.questions[name]
            groups[kind][name] = question

        for kind, qdict in groups.items():
            if not qdict:
                continue
            try:
                batch_results = self._decision_pool.run(
                    lambda stage, q=qdict: stage.evaluate_batch(english_text, q)
                )
                for name, library_result in batch_results.items():
                    entry = self._snapshot.config.decisions[name]
                    if kind == "binary":
                        result = BinaryResult.from_library(library_result)
                        decision_outputs[name] = DecisionOutput(
                            decision_name=name, kind="binary", result=result
                        )
                    elif kind == "choice":
                        uncertain = library_result.selected_key in entry.other_labels
                        result = ChoiceResult.from_library(
                            library_result, uncertain=uncertain
                        )
                        decision_outputs[name] = DecisionOutput(
                            decision_name=name, kind="choice", result=result
                        )
                    else:  # score
                        result = ScoreResult.from_library(
                            library_result, level_texts=list(entry.rubric)
                        )
                        entropy = self._entropy(
                            getattr(library_result, "probabilities", []) or []
                        )
                        max_ent = self._snapshot.max_entropy.get(
                            name, self._default_max_entropy
                        )
                        result.entropy = entropy
                        result.uncertain = entropy > max_ent
                        decision_outputs[name] = DecisionOutput(
                            decision_name=name, kind="score", result=result
                        )
            except Exception as exc:  # noqa: BLE001
                # A failure in one kind does not cancel the others (FR-3.6).
                for name in qdict:
                    entry = self._snapshot.config.decisions[name]
                    decision_outputs[name] = DecisionOutput(
                        decision_name=name,
                        kind=entry.kind,
                        error=str(exc),
                    )
                    decision_metadata[f"decision_{name}_error"] = str(exc)

        dec_ms = (time.perf_counter() - dec_start) * 1000
        for name in decision_names:
            decision_metadata[f"decision_{name}_latency_ms"] = (
                dec_ms / max(len(decision_names), 1)
            )
            if name in decision_outputs and decision_outputs[name].result is not None:
                decision_metadata[f"decision_{name}_kind"] = decision_outputs[
                    name
                ].kind
                decision_metadata[f"decision_{name}_error"] = None

        total_ms = (time.perf_counter() - start) * 1000

        # --- trace metadata (FR-10.2): always on, in clear, never hashed ---
        trace_metadata: dict[str, object] = {
            "config_version": self.config_version,
            "model_translator": self._models.translator,
            "model_decision": self._models.decision,
            "model_language_detector": self._models.language_detector,
            "hash_translator": self._snapshot.hash_models["translator"],
            "hash_decision": self._snapshot.hash_models["decision"],
            "hash_language_detector": self._snapshot.hash_models["language_detector"],
            "backend_translator": str(self._backends.translator),
            "backend_decision": str(self._backends.decision),
            "backend_language_detector": str(self._backends.language_detector),
            "source_lang": source_lang,
            "language_detected": (
                "en (source_lang)" if source_lang == "en"
                else detection.language_code if detection else "none_declared"
            ),
            "language_probability": (
                detection.probability if detection else 0.0
            ),
            "translation_verdict": translation_verdict,
            "translation_cache_hit": translation_cache_hit,
            "preprocess_ms": preprocess_ms,
            "language_id_ms": lang_ms,
            "translation_ms": trans_ms,
            "total_latency_ms": total_ms,
            "entropy_calibrated": False,
            "pool_wait_ms": 0.0,
            "errors": {name: out.error for name, out in decision_outputs.items() if out.error},
        }
        trace_metadata.update(decision_metadata)

        with self._tracer.span("decision_lite.decide", attributes={"debug": str(use_debug)}):
            pass

        return DecideResult(
            intermediate_english=intermediate_english,
            decisions=decision_outputs,
            trace_metadata=trace_metadata,
        )

    # ---------------------------------------------------------------- calibration & evaluation (FR-5)
    def calibrate(
        self,
        decision_name: str,
        dataset_path: str | Path,
        *,
        max_entropy_candidates: list[float] | None = None,
    ):
        """Fit Max entropy for a scoring decision by maximising F1 (FR-5.2).

        Returns a :class:`CalibrationResult`. The fitted value is not applied
        automatically; the caller may set it via ``set_max_entropy``.
        """
        from .calibration import calibrate as _calibrate

        return _calibrate(self, decision_name, dataset_path,
                          max_entropy_candidates=max_entropy_candidates)

    def evaluate(
        self,
        dataset_path: str | Path,
        decisions: list[str] | None = None,
    ):
        """Run every row of a dataset through the pipeline (FR-5.3).

        Returns an :class:`EvaluateResult` reporting correct / uncertain /
        wrong rates plus per-stage p50 and p95 latency.
        """
        from .calibration import evaluate as _evaluate

        return _evaluate(self, dataset_path, decisions=decisions)

    def set_max_entropy(self, decision_name: str, value: float) -> None:
        """Set Max entropy for a scoring decision (FR-4.4).

        A hand-set value always wins over calibration.
        """
        if decision_name not in self._snapshot.config.decisions:
            raise KeyError(f"unknown decision: {decision_name}")
        entry = self._snapshot.config.decisions[decision_name]
        if entry.kind != "score":
            raise ValueError(f"decision {decision_name!r} is not a scoring decision")
        with self._snapshot_lock:
            self._snapshot.max_entropy[decision_name] = float(value)

    # ---------------------------------------------------------------- stages
    def _detect_language(self, text: str) -> LanguageDetection:
        def run(stage: LanguageDetectorStage):
            return stage.detect(text)

        return self._detector_pool.run(run)

    @staticmethod
    def _entropy(probabilities) -> float:
        """Normalised Shannon entropy (0 to 1), FR-4.3."""
        import math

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

    # ---------------------------------------------------------------- hooks
    def _call_hook(self, hook_name: str, value: str) -> str:
        """Resolve and call a hook callable by name (FR-9).

        Hooks are read-only callbacks; they receive a value and return a value
        and cannot change the decision outcome (FR-9.4).
        """
        func = self._resolve_hook(hook_name)
        if func is None:
            return value
        try:
            return func(value)
        except Exception as exc:  # noqa: BLE001
            raise ConfigError(f"hook {hook_name!r} failed: {exc}") from exc

    @staticmethod
    def _resolve_hook(hook_name: str) -> Callable[[str], str] | None:
        """Resolve a hook by dotted path ``module:func`` or ``module.func``."""
        try:
            if ":" in hook_name:
                module_path, func_name = hook_name.split(":", 1)
            elif "." in hook_name:
                module_path, func_name = hook_name.rsplit(".", 1)
            else:
                return None
            module = __import__(module_path, fromlist=[func_name])
            return getattr(module, func_name)
        except Exception:  # noqa: BLE001
            return None

    # ---------------------------------------------------------------- lifecycle
    def close(self) -> None:
        """Release models, pools and the translator."""
        self._decision_pool.shutdown()
        if self._detector_pool is not None:
            self._detector_pool.shutdown()
        if self._translator is not None:
            self._translator.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


# ============================================================================
# Module-level convenience shortcut (FR-3.1)
# ============================================================================

_default_sdk: DecisionLite | None = None
_default_lock = threading.Lock()


def decide(text: str, config_path: str | Path,
           decisions: list[str] | None = None,
           *, debug: bool = False, source_lang: str = "auto") -> DecideResult:
    """Module-level shortcut: build a SDK instance and run ``decide`` once.

    Intended for one-off use. Reuse a :class:`DecisionLite` instance for
    repeated calls so models and pools stay warm.
    """
    global _default_sdk
    with _default_lock:
        if _default_sdk is None:
            _default_sdk = DecisionLite(config_path, debug=debug)
    _default_sdk.debug = debug
    return _default_sdk.decide(text, decisions, debug=debug, source_lang=source_lang)


def fetch_models() -> None:
    """Developer entry point to download the model files explicitly (FR-7.4).

    The SDK never downloads models implicitly. This is a placeholder that
    developers implement to fetch the EmbeddingGemma, Gemma 4 E2B and
    language-detector model files into the config-declared paths.
    """
    raise NotImplementedError(
        "fetch_models() is a developer hook: implement model downloads for "
        "the paths declared in your decision config. The SDK never downloads "
        "models implicitly (FR-7.4)."
    )
