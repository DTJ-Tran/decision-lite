"""Build a :class:`DecisionLite` straight from a YAML string."""

from __future__ import annotations

from .config import DecisionConfig, load_config_from_string
from .sdk import DecisionLite


class YamlDeciderFactory:
    """Takes a decision-config YAML string and builds a :class:`DecisionLite`.

    No config file is read or written: the YAML text is validated in memory
    (same rules as ``load_config``) and handed to ``DecisionLite`` directly.

    Example::

        sdk = YamlDeciderFactory(yaml_text, debug=True).build()
        result = sdk.decide("khách hàng muốn hoàn tiền")
    """

    def __init__(self, content: str, **sdk_kwargs) -> None:
        """
        Args:
            content: the decision config as a YAML string.
            **sdk_kwargs: forwarded to ``DecisionLite`` (``debug``,
                ``max_entropy``, ``enable_otel``).

        Raises:
            ConfigError: the YAML is invalid (raised here, before any model loads).
            ModelError: a model file named in the YAML does not exist.
        """
        self._config: DecisionConfig = load_config_from_string(content)
        self._sdk_kwargs = sdk_kwargs

    @property
    def config(self) -> DecisionConfig:
        return self._config

    def build(self) -> DecisionLite:
        """Return a new ``DecisionLite`` (loads the models; caller should ``close()`` it)."""
        return DecisionLite(self._config, **self._sdk_kwargs)
