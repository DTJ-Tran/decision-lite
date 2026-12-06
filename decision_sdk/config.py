"""Decision config loading, validation and English-cache handling.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

from .exceptions import ConfigError, ModelError

SCHEMA_VERSION = "1"

KNOWN_TOP_LEVEL_KEYS = {
    "schema_version",
    "translation",
    "language_detection",
    "models",
    "backends",
    "decisions",
    "domain_knowledge",
    "concurrency",
    "hooks",
}

KNOWN_DECISION_KEYS = {
    "kind",
    "condition",
    "condition_en",
    "threshold",
    "temperature",
    "normalize_prior",
    "criteria",
    "instructions",
    "instructions_en",
    "scoring_mode",
    "rubric",
    "rubric_en",
    "translate",
}

TRANSLATABLE_DECISION_FIELDS = ("condition", "criteria", "rubric", "instructions")

# Advisory warning patterns (FR-2.7). Double-negative heuristic: "not ... not"
# or "never ... not" style phrasing.
_WARN_PATTERNS = [r"\bunless\b", r"\bexcept\b", r"\bnot\b.*\bnot\b"]


def _hash_key(*parts: str) -> str:
    """SHA-256 cache key (FR-2.6): hash of source text, system prompt, model."""
    h = hashlib.sha256()
    for part in parts:
        h.update(part.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


@dataclass(frozen=True)
class TranslationConfig:
    system_prompt: str
    system_prompt_en: str | None = None
    translate: bool = True


@dataclass(frozen=True)
class LanguageDetectionConfig:
    threshold: float = 0.9


@dataclass(frozen=True)
class ModelsConfig:
    translator: str | None        # None: the caller always passes English (decide(..., source_lang="en"))
    decision: str
    translator_sha256: str | None = None
    decision_sha256: str | None = None
    language_detector: str | None = None
    language_detector_sha256: str | None = None


@dataclass(frozen=True)
class BackendsConfig:
    translator: str = "auto"
    decision: str = "auto"
    language_detector: str = "auto"


@dataclass(frozen=True)
class ConcurrencyConfig:
    decision_workers: int = 4
    detector_workers: int = 1
    translator_workers: int = 1
    serial: bool = False


@dataclass(frozen=True)
class ChoiceCriterion:
    description: str
    description_en: str | None = None
    uncertain: bool = False
    translate: bool = True


@dataclass(frozen=True)
class BinaryDecision:
    kind: Literal["binary"] = "binary"
    condition: str = ""
    condition_en: str | None = None
    threshold: float = 0.5
    temperature: float = 0.0
    normalize_prior: bool = False
    translate: bool = True


@dataclass(frozen=True)
class ChoiceDecision:
    kind: Literal["choice"] = "choice"
    criteria: dict[str, ChoiceCriterion] = field(default_factory=dict)
    instructions: str = ""
    instructions_en: str | None = None
    scoring_mode: int = 0
    temperature: float = 0.0
    normalize_prior: bool = False
    translate: bool = True

    @property
    def other_labels(self) -> list[str]:
        return [k for k, c in self.criteria.items() if c.uncertain]


@dataclass(frozen=True)
class ScoreDecision:
    kind: Literal["score"] = "score"
    rubric: list[str] = field(default_factory=list)
    rubric_en: list[str] | None = None
    instructions: str = ""
    instructions_en: str | None = None
    temperature: float = 0.0
    translate: bool = True


DecisionEntry = BinaryDecision | ChoiceDecision | ScoreDecision


@dataclass(frozen=True)
class HooksConfig:
    preprocess: str | None = None
    postprocess_translation: str | None = None
    trace_redaction: str | None = None


@dataclass(frozen=True)
class DecisionConfig:
    """Fully validated decision config (source language).

    Attributes:
        schema_version: config schema version.
        translation: translation stage settings.
        language_detection: language identification settings.
        models: model file paths.
        backends: per-model backend selection.
        decisions: name -> decision entry.
        domain_knowledge: optional domain knowledge text.
        concurrency: pool sizing.
        hooks: hook names (callables wired up on the SDK instance).
        config_version: hash of the whole config, used for cache invalidation.
        source_path: path the config was loaded from.
    """

    schema_version: str
    translation: TranslationConfig
    language_detection: LanguageDetectionConfig
    models: ModelsConfig
    backends: BackendsConfig
    decisions: dict[str, DecisionEntry]
    domain_knowledge: str
    concurrency: ConcurrencyConfig
    hooks: HooksConfig
    config_version: str
    source_path: str


def load_config(path: str | Path) -> DecisionConfig:
    """Load and validate a decision config from a YAML file (FR-2.1, FR-2.8).

    Raises :class:`ConfigError` on bad YAML, unsupported ``schema_version``,
    unknown keys, a rubric with fewer than two levels, more than one Other
    label, or a missing model file.
    """
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    return _build_config(raw, str(path))


def load_config_from_string(content: str) -> DecisionConfig:
    """Load and validate a decision config from YAML text, with the same rules as ``load_config``.

    Nothing is read from or written to disk, so a caller can generate a config in memory.
    """
    try:
        raw = yaml.safe_load(content)
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML: {exc}") from exc
    return _build_config(raw, "<string>")


def _build_config(raw: Any, source_path: str) -> DecisionConfig:
    if not isinstance(raw, dict):
        raise ConfigError(f"config must contain a top-level mapping, got {type(raw).__name__}")

    unknown = set(raw) - KNOWN_TOP_LEVEL_KEYS
    if unknown:
        raise ConfigError(f"unknown config keys: {sorted(unknown)}")

    if raw.get("schema_version") != SCHEMA_VERSION:
        raise ConfigError(
            f"unsupported schema_version {raw.get('schema_version')!r}; "
            f"expected {SCHEMA_VERSION!r}"
        )

    # --- models (validated for existence early, FR-2.8) ---
    models_raw = raw.get("models") or {}
    if not isinstance(models_raw, dict):
        raise ConfigError("models must be a mapping")
    translator_path = models_raw.get("translator") or None     # optional: English-only use needs no translator
    decision_path = models_raw.get("decision")
    lang_detector_path = models_raw.get("language_detector")
    if not decision_path:
        raise ConfigError("models.decision is required")
    for label, p in (("models.translator", translator_path), ("models.decision", decision_path)):
        if p and not Path(p).is_file():
            raise ModelError(f"model file not found ({label}): {p}")
    if lang_detector_path and not Path(lang_detector_path).is_file():
        raise ModelError(f"model file not found (models.language_detector): {lang_detector_path}")

    # --- translation ---
    translation_raw = raw.get("translation") or {}
    if not isinstance(translation_raw, dict):
        raise ConfigError("translation must be a mapping")
    translation = TranslationConfig(
        system_prompt=str(translation_raw.get("system_prompt", "")),
        system_prompt_en=translation_raw.get("system_prompt_en"),
        translate=bool(translation_raw.get("translate", True)),
    )

    # --- language detection ---
    ld_raw = raw.get("language_detection") or {}
    if not isinstance(ld_raw, dict):
        raise ConfigError("language_detection must be a mapping")
    language_detection = LanguageDetectionConfig(
        threshold=float(ld_raw.get("threshold", 0.9))
    )

    # --- backends ---
    backends_raw = raw.get("backends") or {}
    if not isinstance(backends_raw, dict):
        raise ConfigError("backends must be a mapping")
    backends = BackendsConfig(
        translator=str(backends_raw.get("translator", "auto")),
        decision=str(backends_raw.get("decision", "auto")),
        language_detector=str(backends_raw.get("language_detector", "auto")),
    )

    # --- concurrency ---
    concurrency_raw = raw.get("concurrency") or {}
    if not isinstance(concurrency_raw, dict):
        raise ConfigError("concurrency must be a mapping")
    concurrency = ConcurrencyConfig(
        decision_workers=int(concurrency_raw.get("decision_workers", 4)),
        detector_workers=int(concurrency_raw.get("detector_workers", 1)),
        translator_workers=int(concurrency_raw.get("translator_workers", 1)),
        serial=bool(concurrency_raw.get("serial", False)),
    )

    # --- hooks ---
    hooks_raw = raw.get("hooks") or {}
    if not isinstance(hooks_raw, dict):
        raise ConfigError("hooks must be a mapping")
    hooks = HooksConfig(
        preprocess=hooks_raw.get("preprocess"),
        postprocess_translation=hooks_raw.get("postprocess_translation"),
        trace_redaction=hooks_raw.get("trace_redaction"),
    )

    # --- domain knowledge ---
    domain_knowledge = str(raw.get("domain_knowledge") or "")

    # --- decisions ---
    decisions_raw = raw.get("decisions") or {}
    if not isinstance(decisions_raw, dict):
        raise ConfigError("decisions must be a mapping")
    decisions: dict[str, DecisionEntry] = {}
    for name, entry_raw in decisions_raw.items():
        if not isinstance(entry_raw, dict):
            raise ConfigError(f"decision {name!r} must be a mapping")
        unknown_keys = set(entry_raw) - KNOWN_DECISION_KEYS
        if unknown_keys:
            raise ConfigError(
                f"decision {name!r} has unknown keys: {sorted(unknown_keys)}"
            )
        kind = entry_raw.get("kind")
        if kind not in ("binary", "choice", "score"):
            raise ConfigError(f"decision {name!r} missing or invalid 'kind'")

        translate = bool(entry_raw.get("translate", True))

        if kind == "binary":
            condition = str(entry_raw.get("condition", ""))
            if not condition:
                raise ConfigError(f"decision {name!r}: binary requires 'condition'")
            entry: DecisionEntry = BinaryDecision(
                condition=condition,
                condition_en=entry_raw.get("condition_en"),
                threshold=float(entry_raw.get("threshold", 0.5)),
                temperature=float(entry_raw.get("temperature", 0.0)),
                normalize_prior=bool(entry_raw.get("normalize_prior", False)),
                translate=translate,
            )
        elif kind == "choice":
            criteria_raw = entry_raw.get("criteria") or {}
            if not isinstance(criteria_raw, dict):
                raise ConfigError(f"decision {name!r}: 'criteria' must be a mapping")
            criteria: dict[str, ChoiceCriterion] = {}
            for key, crit in criteria_raw.items():
                if not isinstance(crit, dict):
                    raise ConfigError(
                        f"decision {name!r}: criterion {key!r} must be a mapping"
                    )
                description = str(crit.get("description", ""))
                if not description:
                    raise ConfigError(
                        f"decision {name!r}: criterion {key!r} requires 'description'"
                    )
                criteria[key] = ChoiceCriterion(
                    description=description,
                    description_en=crit.get("description_en"),
                    uncertain=bool(crit.get("uncertain", False)),
                    translate=bool(crit.get("translate", True)),
                )
            if not criteria:
                raise ConfigError(f"decision {name!r}: choice requires at least one criterion")
            other_labels = [k for k, c in criteria.items() if c.uncertain]
            if len(other_labels) > 1:
                raise ConfigError(
                    f"decision {name!r}: at most one Other label (uncertain:true), "
                    f"found {len(other_labels)}: {other_labels}"
                )
            entry = ChoiceDecision(
                criteria=criteria,
                instructions=str(entry_raw.get("instructions", "")),
                instructions_en=entry_raw.get("instructions_en"),
                scoring_mode=int(entry_raw.get("scoring_mode", 0)),
                temperature=float(entry_raw.get("temperature", 0.0)),
                normalize_prior=bool(entry_raw.get("normalize_prior", False)),
                translate=translate,
            )
        else:  # score
            rubric_raw = entry_raw.get("rubric") or []
            if not isinstance(rubric_raw, list) or len(rubric_raw) < 2:
                raise ConfigError(
                    f"decision {name!r}: score requires a 'rubric' with at least two levels"
                )
            rubric = [str(level) for level in rubric_raw]
            entry = ScoreDecision(
                rubric=rubric,
                rubric_en=entry_raw.get("rubric_en"),
                instructions=str(entry_raw.get("instructions", "")),
                instructions_en=entry_raw.get("instructions_en"),
                temperature=float(entry_raw.get("temperature", 0.0)),
                translate=translate,
            )
        decisions[name] = entry

    config_version = _compute_config_version(
        translation, language_detection, models_raw, backends, concurrency,
        hooks, domain_knowledge, decisions,
    )

    return DecisionConfig(
        schema_version=SCHEMA_VERSION,
        translation=translation,
        language_detection=language_detection,
        models=ModelsConfig(
            translator=str(translator_path) if translator_path else None,
            translator_sha256=models_raw.get("translator_sha256"),
            decision=str(decision_path),
            decision_sha256=models_raw.get("decision_sha256"),
            language_detector=lang_detector_path,
            language_detector_sha256=models_raw.get("language_detector_sha256"),
        ),
        backends=backends,
        decisions=decisions,
        domain_knowledge=domain_knowledge,
        concurrency=concurrency,
        hooks=hooks,
        config_version=config_version,
        source_path=source_path,
    )


def _compute_config_version(*parts: Any) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(repr(part).encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Config preview (FR-2.7): source entries beside English versions + warnings.
# ---------------------------------------------------------------------------

_DOUBLE_NEG_RE = re.compile(r"\bnot\b.*\bnot\b", re.IGNORECASE)


def preview_entries(config: DecisionConfig, english: dict[str, str]) -> list[dict[str, Any]]:
    """Build a preview of source entries beside their English versions.

    Returns a list of dicts with ``field``, ``source``, ``english`` and an
    optional ``warning`` (advisory only, FR-2.7).
    """
    rows: list[dict[str, Any]] = []

    def add(field_name: str, source: str, english_text: str) -> None:
        warning = None
        if source:
            for pat in _WARN_PATTERNS:
                if re.search(pat, source, re.IGNORECASE):
                    warning = (
                        "condition contains 'unless'/'except' or a double negative "
                        "(advisory only)"
                    )
                    break
        rows.append(
            {"field": field_name, "source": source, "english": english_text, "warning": warning}
        )

    # translation system prompt
    add("translation.system_prompt", config.translation.system_prompt,
        english.get("translation.system_prompt", config.translation.system_prompt))

    # domain knowledge
    if config.domain_knowledge:
        add("domain_knowledge", config.domain_knowledge,
            english.get("domain_knowledge", config.domain_knowledge))

    # per-decision translatable fields
    for name, entry in config.decisions.items():
        prefix = f"decisions.{name}"
        if entry.kind == "binary":
            add(f"{prefix}.condition", entry.condition,
                english.get(f"{prefix}.condition", entry.condition))
        elif entry.kind == "choice":
            add(f"{prefix}.instructions", entry.instructions,
                english.get(f"{prefix}.instructions", entry.instructions))
            for key, crit in entry.criteria.items():
                add(f"{prefix}.criteria.{key}.description", crit.description,
                    english.get(f"{prefix}.criteria.{key}.description", crit.description))
        else:  # score
            add(f"{prefix}.instructions", entry.instructions,
                english.get(f"{prefix}.instructions", entry.instructions))
            for i, level in enumerate(entry.rubric):
                add(f"{prefix}.rubric[{i}]", level,
                    english.get(f"{prefix}.rubric[{i}]", level))

    return rows


def has_warning(row: dict[str, Any]) -> bool:
    return bool(row.get("warning"))
