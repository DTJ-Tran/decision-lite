"""English-only use: no translator model, ``source_lang="en"``, and a config built in memory.

These tests need only the decision model. They skip when it is not on disk.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from decision_sdk import (
    DecisionLite,
    TranslationError,
    YamlDeciderFactory,
    load_config_from_string,
)
from decision_sdk.exceptions import ConfigError, ModelError
from decision_sdk.results import ChoiceResult

# The embedding model sits in utils/embedding_model/. Set EMBEDDING_MODEL_PATH to use another copy.
DECISION_MODEL = Path(os.environ.get(
    "EMBEDDING_MODEL_PATH",
    Path(__file__).resolve().parents[2] / "embedding_model" / "embeddinggemma-2-text-270m.litertlm"))
needs_model = pytest.mark.skipif(not DECISION_MODEL.is_file(), reason="decision model not on disk")


def yaml_text(translator: str | None = None, criteria: dict[str, str] | None = None) -> str:
    criteria = criteria or {
        "entertainment": "Rules and limits for entertaining guests and customers",
        "approval": "Who has authority to approve spending, and approval tiers",
        "other": "None of the above categories apply",
    }
    lines = ['schema_version: "1"', "models:"]
    if translator:
        lines.append(f"  translator: {translator}")
    lines += [f"  decision: {DECISION_MODEL}",
              "backends:", "  decision: cpu", "  language_detector: cpu",
              "concurrency:", "  decision_workers: 1", "  serial: true",
              "decisions:", "  place:", "    kind: choice", "    instructions: Place the concept in the right context.",
              "    criteria:"]
    for key, description in criteria.items():
        lines += [f"      {key}:", f"        description: {description}"]
        if key == "other":
            lines.append("        uncertain: true")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- config (no model is loaded)

@needs_model
def test_translator_is_optional_in_the_config():
    config = load_config_from_string(yaml_text())
    assert config.models.translator is None
    assert "place" in config.decisions


def test_decision_model_is_still_required():
    with pytest.raises(ConfigError, match="models.decision is required"):
        load_config_from_string('schema_version: "1"\nmodels: {}\ndecisions: {}\n')


def test_a_translator_that_is_named_must_exist():
    text = ('schema_version: "1"\nmodels:\n  translator: missing.litertlm\n  decision: also-missing.litertlm\n'
            'decisions: {}\n')
    with pytest.raises(ModelError, match="models.translator"):
        load_config_from_string(text)


def test_invalid_yaml_text_is_a_config_error():
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config_from_string("decisions: [\n  broken: :\n")


@needs_model
def test_the_yaml_factory_imports_and_validates_without_loading_a_model():
    factory = YamlDeciderFactory(yaml_text())
    assert factory.config.models.translator is None


# ---------------------------------------------------------------- the SDK with the real decision model

@needs_model
def test_english_text_is_decided_without_a_translator():
    sdk = DecisionLite(load_config_from_string(yaml_text()))
    try:
        result = sdk.decide("The Director of Finance approves spending above the cap.",
                            decisions=["place"], source_lang="en")
        out = result.decisions["place"]
        assert out.error is None and isinstance(out.result, ChoiceResult)
        assert out.result.selected_key == "approval"
        assert result.trace_metadata["translation_verdict"] == "skipped"
        assert result.trace_metadata["source_lang"] == "en"
        assert result.trace_metadata["language_detected"] == "en (source_lang)"
    finally:
        sdk.close()


@needs_model
def test_text_that_needs_translation_is_refused_when_there_is_no_translator():
    sdk = DecisionLite(load_config_from_string(yaml_text()))
    try:
        with pytest.raises(TranslationError, match="source_lang='en'"):
            sdk.decide("Giám đốc phê duyệt các khoản chi vượt định mức.")          # source_lang defaults to "auto"
    finally:
        sdk.close()


@needs_model
def test_an_unknown_source_lang_is_rejected():
    sdk = DecisionLite(load_config_from_string(yaml_text()))
    try:
        with pytest.raises(ValueError, match="source_lang"):
            sdk.decide("hello", source_lang="vi")
    finally:
        sdk.close()


@needs_model
def test_decide_batch_passes_source_lang_through():
    sdk = DecisionLite(load_config_from_string(yaml_text()))
    try:
        results = sdk.decide_batch(["Who can approve over-limit expenses?",
                                    "How much can we spend on entertaining clients?"], source_lang="en")
        assert [r.decisions["place"].result.selected_key for r in results] == ["approval", "entertainment"]
    finally:
        sdk.close()


@needs_model
def test_reload_accepts_a_config_object():
    sdk = DecisionLite(load_config_from_string(yaml_text()))
    try:
        sdk.reload(load_config_from_string(yaml_text(criteria={
            "fuel": "Fuel and vehicle running costs",
            "office": "Office rent and supplies",
            "other": "None of the above categories apply"})))
        result = sdk.decide("Rent for branch offices needs a lease contract.", decisions=["place"], source_lang="en")
        assert result.decisions["place"].result.selected_key == "office"
    finally:
        sdk.close()
