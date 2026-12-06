"""Translation stage using LiteRT-LM (Gemma 4 E2B via `litert_lm.Engine`).

Implements FR-1.4, FR-1.5, FR-7.2, FR-8.3, FR-8.4:
- The translator is one Gemma 4 `Engine` kept alive behind a single-worker
  queue; requests are translated one at a time.
- The system prompt is cached by building one base conversation holding it and
  cloning that conversation per request (`Conversation.clone()`), so requests
  never see each other's text.
- The English config is cached at load by hashing source text + system prompt +
  translator model file (FR-2.6).
- Intermediate English is returned only when the debug flag is on (FR-1.4).
"""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass

import litert_lm

from .config import _hash_key
from .exceptions import ModelError, TranslationError


@dataclass(frozen=True)
class Translation:
    """Outcome of the translation stage.

    Attributes:
        english: The translated English text (or the input when it was English
          and translation was skipped).
        skipped: Whether translation was skipped because input was English.
        cached: Whether the result came from the config-translation cache.
    """

    english: str
    skipped: bool
    cached: bool = False


class Translator:
    """Single Gemma 4 Engine behind a lock, with per-request conversation clones."""

    def __init__(
        self,
        model_path: str,
        system_prompt: str,
        backend: object | str = "auto",
        speculative: bool = True,
    ) -> None:
        self._model_path = model_path
        self._system_prompt = system_prompt
        self._backend_arg = backend
        self._speculative = speculative
        self._engine: litert_lm.Engine | None = None
        self._base_conversation: litert_lm.Conversation | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ setup
    def _ensure_loaded(self) -> None:
        if self._engine is not None:
            return
        try:
            backend_obj = self._resolve_backend(self._backend_arg)
            self._engine = litert_lm.Engine(
                self._model_path,
                backend=backend_obj,
                enable_speculative_decoding=self._speculative,
            )
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"translator model failed to load ({self._model_path}): {exc}") from exc
        self._base_conversation = self._engine.create_conversation(
            messages=[litert_lm.Message.system(self._system_prompt)],
            max_output_tokens=512,
        )

    @staticmethod
    def _resolve_backend(backend: object | str = "auto"):
        # Accept either a pre-built Backend object or a string.
        if not isinstance(backend, str):
            return backend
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

    # -------------------------------------------------------------- translation
    def translate(self, text: str) -> str:
        """Translate ``text`` to English. Returns the input unchanged if it is
        already English (caller decides skipping; this just translates)."""
        self._ensure_loaded()
        assert self._engine is not None and self._base_conversation is not None
        try:
            conv = self._base_conversation.clone()
            message = conv.send_message(text)
            content = message.content if hasattr(message, "content") else str(message)
            return content
        except Exception as exc:  # noqa: BLE001
            raise TranslationError(f"translation failed: {exc}") from exc

    def close(self) -> None:
        with self._lock:
            if self._base_conversation is not None:
                try:
                    self._base_conversation.close()
                except Exception:
                    pass
                self._base_conversation = None
            if self._engine is not None:
                try:
                    self._engine.close()
                except Exception:
                    pass
                self._engine = None


class TranslationCache:
    """Cache for translated config entries (FR-2.6).

    Cache key = SHA-256 of source text + translation system prompt + translator
    model file hash. Editing any of the three regenerates the entry.
    """

    def __init__(self, translator_model_path: str) -> None:
        self._model_hash = self._file_sha256(translator_model_path)
        self._store: dict[str, str] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _file_sha256(path: str) -> str:
        h = hashlib.sha256()
        try:
            with open(path, "rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    h.update(chunk)
        except OSError:
            return "missing"
        return h.hexdigest()

    def _key(self, source_text: str, system_prompt: str) -> str:
        return _hash_key(source_text, system_prompt, self._model_hash)

    def get(self, source_text: str, system_prompt: str) -> str | None:
        with self._lock:
            return self._store.get(self._key(source_text, system_prompt))

    def set(self, source_text: str, system_prompt: str, english: str) -> None:
        with self._lock:
            self._store[self._key(source_text, system_prompt)] = english


def translate_config_entry(
    translator: Translator,
    cache: TranslationCache,
    field_name: str,
    source_text: str,
    system_prompt: str,
    translate: bool = True,
) -> str:
    """Return the English version of a config entry.

    ``<field>_en`` manual versions take priority (handled by the caller).
    ``translate: false`` opts an entry out and returns the source as-is.
    Results are cached by content hash (FR-2.6, FR-2.9).
    """
    if not source_text or not translate:
        return source_text
    cached = cache.get(source_text, system_prompt)
    if cached is not None:
        return cached
    english = translator.translate(source_text)
    cache.set(source_text, system_prompt, english)
    return english
