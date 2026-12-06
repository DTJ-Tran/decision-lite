"""DecisionLite SDK.

An embeddable, domain-agnostic Python SDK that turns text in any language into a
structured decision. It translates to English with a small language model
(LiteRT-LM), then decides with the MediaPipe Decision Maker.

Public API:
    DecisionLite          -- main SDK class
    decide                -- convenience module-level shortcut
    DecisionConfig        -- loaded decision config
    ChoiceResult / BinaryResult / ScoreResult  -- result types
    ConfigError / TranslationError / DetectionError / ModelError / DecisionError
"""

from .calibration import CalibrationResult, EvaluateResult, DatasetRow
from .config import DecisionConfig, load_config_from_string
from .exceptions import (
    ConfigError,
    DetectionError,
    DecisionError,
    ModelError,
    TranslationError,
)
from .results import BinaryResult, ChoiceResult, ScoreResult
from .sdk import DecisionLite, decide
from .deciders import YamlDeciderFactory

__all__ = [
    "DecisionLite",
    "decide",
    "DecisionConfig",
    "load_config_from_string",
    "YamlDeciderFactory",
    "CalibrationResult",
    "EvaluateResult",
    "DatasetRow",
    "ChoiceResult",
    "BinaryResult",
    "ScoreResult",
    "ConfigError",
    "DetectionError",
    "DecisionError",
    "ModelError",
    "TranslationError",
]

__version__ = "0.1.0"
