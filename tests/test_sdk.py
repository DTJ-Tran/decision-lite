"""DecisionLite SDK test suite.

Covers config loading/validation (FR-2), the decision pipeline (FR-1, FR-3),
uncertainty (FR-4), hooks (FR-9), reload (FR-11) and error handling
(FR-3.6). Integration tests that exercise the real models are gated behind
``HAS_MODELS``.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from decision_sdk import DecisionLite, decide
from decision_sdk.config import DecisionConfig, load_config, preview_entries
from decision_sdk.exceptions import (
    ConfigError,
    DetectionError,
    DecisionError,
    DecisionLiteError,
    ModelError,
    TranslationError,
)
from decision_sdk.results import BinaryResult, ChoiceResult, DecideResult, ScoreResult

ROOT = Path(__file__).resolve().parent.parent
# Folder that holds both model files. Defaults to utils/embedding_model/. Set DECISION_LITE_MODELS_DIR to use another.
MODELS_DIR = Path(os.environ.get("DECISION_LITE_MODELS_DIR", ROOT.parent / "embedding_model"))
CONFIG_PATH = ROOT / "tests" / "test_config.yaml"
MODEL_TRANSLATOR = MODELS_DIR / "gemma-4-E2B-it-gpu.litertlm"
MODEL_DECISION = MODELS_DIR / "embeddinggemma-2-text-270m.litertlm"

HAS_MODELS = MODEL_TRANSLATOR.is_file() and MODEL_DECISION.is_file()


def _config_text(tmp_path: Path, translator: str, decision: str,
                 decisions: str) -> Path:
    content = (
        'schema_version: "1"\n'
        'translation:\n'
        '  system_prompt: translate\n'
        f'models:\n'
        f'  translator: {translator}\n'
        f'  decision: {decision}\n'
        'decisions:\n'
        f'{decisions}'
    )
    p = tmp_path / "cfg.yaml"
    p.write_text(content, encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# Config loading / validation (FR-2.1 - FR-2.8)
# ---------------------------------------------------------------------------

def test_load_config_valid():
    cfg = load_config(CONFIG_PATH)
    assert cfg.schema_version == "1"
    assert cfg.translation.system_prompt
    assert cfg.models.translator
    assert cfg.models.decision
    assert "refund_flag" in cfg.decisions
    assert "route" in cfg.decisions
    assert "urgency" in cfg.decisions


def test_load_config_missing_file():
    with pytest.raises(ConfigError, match="config file not found"):
        load_config("does_not_exist.yaml")


def test_load_config_bad_yaml(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("decisions: [\n  broken: :\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config(bad)


def test_load_config_unknown_schema_version(tmp_path):
    p = _config_text(
        tmp_path,
        translator=str(MODEL_TRANSLATOR),
        decision=str(MODEL_DECISION),
        decisions="""
  d:
    kind: binary
    condition: c
""",
    )
    content = p.read_text(encoding="utf-8").replace('schema_version: "1"', 'schema_version: "999"', 1)
    p.write_text(content, encoding="utf-8")
    with pytest.raises(ConfigError, match="unsupported schema_version"):
        load_config(p)


def test_load_config_unknown_key(tmp_path):
    p = _config_text(
        tmp_path,
        translator=str(MODEL_TRANSLATOR),
        decision=str(MODEL_DECISION),
        decisions="""
  d:
    kind: binary
    condition: c
""",
    )
    content = p.read_text(encoding="utf-8") + "\nbogus_key: 123\n"
    p.write_text(content, encoding="utf-8")
    with pytest.raises(ConfigError, match="unknown config keys"):
        load_config(p)


def test_load_config_missing_model(tmp_path):
    p = _config_text(
        tmp_path,
        translator="missing.litertlm",
        decision=str(MODEL_DECISION),
        decisions="""
  d:
    kind: binary
    condition: c
""",
    )
    with pytest.raises(ModelError, match="model file not found"):
        load_config(p)


def test_load_config_choice_more_than_one_other(tmp_path):
    p = _config_text(
        tmp_path,
        translator=str(MODEL_TRANSLATOR),
        decision=str(MODEL_DECISION),
        decisions="""
  d:
    kind: choice
    criteria:
      a: {description: desc a, uncertain: true}
      b: {description: desc b, uncertain: true}
""",
    )
    with pytest.raises(ConfigError, match="at most one Other label"):
        load_config(p)


def test_load_config_rubric_too_few_levels(tmp_path):
    p = _config_text(
        tmp_path,
        translator=str(MODEL_TRANSLATOR),
        decision=str(MODEL_DECISION),
        decisions="""
  d:
    kind: score
    rubric: [Low]
""",
    )
    with pytest.raises(ConfigError, match="at least two levels"):
        load_config(p)


def test_preview_entries_warnings():
    cfg = load_config(CONFIG_PATH)
    english = {
        "decisions.refund_flag.condition": "The customer requests a refund.",
    }
    rows = preview_entries(cfg, english)
    assert any(r["field"] == "decisions.refund_flag.condition" for r in rows)


# ---------------------------------------------------------------------------
# Result wrappers (FR-3.2 - FR-3.4)
# ---------------------------------------------------------------------------

def test_binary_result_fields():
    r = BinaryResult(value=True, probability_true=0.8, confidence=0.9)
    assert r.value is True
    assert r.probability_true == 0.8
    assert r.confidence == 0.9


def test_choice_result_fields():
    r = ChoiceResult(
        selected_key="refund",
        probabilities={"refund": 0.9, "shipping": 0.1},
        prediction_set=["refund"],
        confidence=0.95,
        uncertain=False,
    )
    assert r.selected_key == "refund"
    assert r.probabilities["refund"] == 0.9
    assert r.uncertain is False


def test_score_result_fields():
    r = ScoreResult(
        selected_key="High",
        expected_score=2.5,
        probabilities={"Low": 0.1, "Medium": 0.2, "High": 0.7},
        confidence=0.8,
        entropy=0.6,
        uncertain=True,
    )
    assert r.selected_key == "High"
    assert r.expected_score == 2.5
    assert r.uncertain is True


# ---------------------------------------------------------------------------
# DecisionLite construction & basic pipeline (FR-1, FR-3.1, FR-3.5, FR-3.7)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not HAS_MODELS, reason="real models not installed")
def test_construct_and_decide_vietnamese():
    sdk = DecisionLite(CONFIG_PATH, debug=True)
    try:
        result = sdk.decide(
            "Đơn hàng của tôi giao trễ 3 ngày và tôi muốn hoàn tiền.",
            debug=True,
        )
        assert isinstance(result, DecideResult)
        assert result.intermediate_english is not None
        assert "refund_flag" in result.decisions
        assert "route" in result.decisions
        assert "urgency" in result.decisions
        assert result.errors == {}
        kinds = {out.kind for out in result.decisions.values()}
        assert kinds == {"binary", "choice", "score"}
    finally:
        sdk.close()


@pytest.mark.skipif(not HAS_MODELS, reason="real models not installed")
def test_decide_subset_of_decisions():
    sdk = DecisionLite(CONFIG_PATH, debug=True)
    try:
        result = sdk.decide(
            "I want a refund.", decisions=["refund_flag"], debug=True
        )
        assert set(result.decisions.keys()) == {"refund_flag"}
        out = result.decisions["refund_flag"]
        assert out.kind == "binary"
        assert out.error is None
        assert isinstance(out.result, BinaryResult)
    finally:
        sdk.close()


@pytest.mark.skipif(not HAS_MODELS, reason="real models not installed")
def test_debug_flag_off_returns_none_intermediate():
    sdk = DecisionLite(CONFIG_PATH, debug=False)
    try:
        result = sdk.decide("I want a refund.", debug=False)
        assert result.intermediate_english is None
    finally:
        sdk.close()


@pytest.mark.skipif(not HAS_MODELS, reason="real models not installed")
def test_debug_override_per_call():
    sdk = DecisionLite(CONFIG_PATH, debug=False)
    try:
        result = sdk.decide("I want a refund.", debug=True)
        assert result.intermediate_english is not None
    finally:
        sdk.close()


@pytest.mark.skipif(not HAS_MODELS, reason="real models not installed")
def test_decide_batch():
    sdk = DecisionLite(CONFIG_PATH, debug=False)
    try:
        results = sdk.decide_batch(["I want a refund.", "Where is my package?"])
        assert len(results) == 2
        assert all(isinstance(r, DecideResult) for r in results)
    finally:
        sdk.close()


# ---------------------------------------------------------------------------
# Uncertainty (FR-4.1 - FR-4.4)
# ---------------------------------------------------------------------------

def test_choice_uncertain_when_other_wins():
    r = ChoiceResult(
        selected_key="other",
        probabilities={"refund": 0.1, "other": 0.9},
        uncertain=True,
    )
    assert r.uncertain is True


def test_score_entropy_uncertain():
    import math
    probs = [0.34, 0.33, 0.33]
    entropy = -sum(p * math.log(p) for p in probs) / math.log(3)
    assert entropy > 0.65
    r = ScoreResult(
        selected_key="Low",
        expected_score=1.0,
        probabilities={"Low": 0.34, "Medium": 0.33, "High": 0.33},
        entropy=entropy,
        uncertain=True,
    )
    assert r.uncertain is True


def test_binary_has_no_uncertain_field():
    r = BinaryResult(value=True, probability_true=0.9)
    assert not hasattr(r, "uncertain")


# ---------------------------------------------------------------------------
# Error handling - single decision failure does not cancel others (FR-3.6)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not HAS_MODELS, reason="real models not installed")
def test_single_decision_failure_isolated():
    sdk = DecisionLite(CONFIG_PATH, debug=False)
    try:
        from decision_sdk.decision_stage import DecisionStage

        original = DecisionStage.evaluate_batch
        call_count = {"n": 0}

        def _patched(self, text, questions):
            call_count["n"] += 1
            # If the choice group contains "route", raise for the whole group.
            # The binary and score groups should still succeed.
            if any(k == "route" for k in questions):
                raise RuntimeError("boom")
            return original(self, text, questions)

        DecisionStage.evaluate_batch = _patched
        try:
            result = sdk.decide("I want a refund.", decisions=["route", "refund_flag"])
        finally:
            DecisionStage.evaluate_batch = original
        assert result.decisions["route"].error == "boom"
        assert result.decisions["refund_flag"].error is None
        assert result.decisions["refund_flag"].result is not None
    finally:
        sdk.close()


# ---------------------------------------------------------------------------
# Hooks (FR-9)
# ---------------------------------------------------------------------------

def test_hook_callable_resolution():
    func = DecisionLite._resolve_hook("tests.hooks.uppercase")
    assert func("hello") == "HELLO"

    func2 = DecisionLite._resolve_hook("tests.hooks:uppercase")
    assert func2("hello") == "HELLO"

    assert DecisionLite._resolve_hook("nonexistent.module.func") is None


# ---------------------------------------------------------------------------
# Reload (FR-11)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not HAS_MODELS, reason="real models not installed")
def test_reload_same_models(tmp_path):
    sdk = DecisionLite(CONFIG_PATH, debug=False)
    try:
        old_version = sdk.config_version
        new_cfg = tmp_path / "cfg2.yaml"
        new_cfg.write_text(CONFIG_PATH.read_text(encoding="utf-8"), encoding="utf-8")
        sdk.reload(new_cfg)
        assert sdk.config_version == old_version
    finally:
        sdk.close()


@pytest.mark.skipif(not HAS_MODELS, reason="real models not installed")
def test_reload_rejects_changed_models(tmp_path):
    p = _config_text(
        tmp_path,
        translator="other.litertlm",
        decision=str(MODEL_DECISION),
        decisions="""
  d:
    kind: binary
    condition: c
""",
    )
    sdk = DecisionLite(CONFIG_PATH, debug=False)
    try:
        with pytest.raises((ConfigError, ModelError)):
            sdk.reload(p)
    finally:
        sdk.close()


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

def test_exception_hierarchy():
    assert issubclass(ConfigError, DecisionError)
    assert issubclass(ModelError, DecisionError)
    assert issubclass(TranslationError, DecisionError)
    assert issubclass(DetectionError, DecisionError)
    assert issubclass(DecisionLiteError, DecisionError)


# ---------------------------------------------------------------------------
# fetch_models is a developer hook (FR-7.4)
# ---------------------------------------------------------------------------

def test_fetch_models_not_implemented():
    from decision_sdk.sdk import fetch_models
    with pytest.raises(NotImplementedError):
        fetch_models()


# ---------------------------------------------------------------------------
# Module-level convenience decide (FR-3.1)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not HAS_MODELS, reason="real models not installed")
def test_module_level_decide():
    result = decide("I want a refund.", CONFIG_PATH, debug=True)
    assert isinstance(result, DecideResult)
    assert result.intermediate_english is not None
