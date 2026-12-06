"""Typed exceptions raised by the DecisionLite SDK.

Each exception names the pipeline stage that failed so callers can tell exactly
where things went wrong.
"""


class DecisionError(Exception):
    """Base class for all DecisionLite SDK errors."""


class ConfigError(DecisionError):
    """Raised when the decision config is invalid or cannot be loaded."""


class ModelError(DecisionError):
    """Raised when a model file is missing, unreadable, or fails to load."""


class TranslationError(DecisionError):
    """Raised when the translation stage fails."""


class DetectionError(DecisionError):
    """Raised when language identification fails."""


class DecisionLiteError(DecisionError):
    """Raised when the decision-making stage fails."""


__all__ = [
    "DecisionError",
    "ConfigError",
    "ModelError",
    "TranslationError",
    "DetectionError",
    "DecisionLiteError",
]
