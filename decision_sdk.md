# DecisionLite: Functional Requirements

An embeddable, domain-agnostic Python SDK that turns text in any language into a structured decision. It translates to English with a small language model (LiteRT-LM), then decides with the MediaPipe Decision Maker. Terms in **bold** are defined in `CONTEXT.md`.

Out of scope for now: a command-line tool (every operation below is a Python call, so a CLI can wrap them later).

## 1. Pipeline

```
input -> preprocess hook -> Language identification -> (Translation stage if not English)
      -> postprocess_translation hook -> decisions -> result
```

- **FR-1.1** Three kinds of **Decision**: **Binary decision**, **Choice decision**, **Scoring decision**.
- **FR-1.2** **Language identification** uses the MediaPipe `LanguageDetector` (`language_detector.tflite`, 110 languages, includes `vi` and `en`). Translation is skipped only when the detector reports `en` above a confidence threshold (default 0.9). Short inputs, mixed text, unknown codes and every non-`en` code (including romanised variants such as `hi-Latn`) are translated.
- **FR-1.3** A caller can override per call with `source_lang="en"` (force skip) or `"auto"`.
- **FR-1.4** The **Translation stage** is invisible to the caller by default. **Intermediate English** is returned only when the debug flag is on.
- **FR-1.5** Translation uses a developer-customisable system prompt (style, keywords, terminology) taken from the **Decision config**.

## 2. Decision config (YAML)

- **FR-2.1** One YAML file sets the translation prompt, the decisions, **Domain knowledge**, models, concurrency and hooks. It is read with a safe loader, unknown keys are rejected, and it carries a `schema_version`.
- **FR-2.2** Each decision mirrors the Decision Maker question fields:
  - `binary`: `condition`, `threshold`, `temperature`, `normalize_prior`
  - `choice`: `criteria` (key to description), `instructions`, `scoring_mode`, `temperature`, `normalize_prior`
  - `score`: `rubric` (ordered list of level text), `instructions`, `temperature`
- **FR-2.3** **Domain knowledge** enters only through the wording of a `condition`, a criteria description, or a rubric level. Nothing is added to the input text at request time. This is configured in the YAML, and the translation system prompt carries any glossary.
- **FR-2.4** The meaning of a binary outcome is set by the `condition` text. There is no separate label field. Binary results keep the library's fixed fields.
- **FR-2.5** Config entries may be written in any language. By default each entry is translated by the SLM at load and the **English config** is cached. `translate: false` opts an entry out. `<field>_en` supplies a manual English version and takes priority over both.
- **FR-2.6** The cache key is the hash of the source text, the translation system prompt and the translator model file. Editing any of the three regenerates the entry.
- **FR-2.7** A config preview shows each source entry beside its English version and warns on conditions containing "unless", "except" or a double negative (advisory only).
- **FR-2.8** Config load fails early on bad YAML, an unsupported `schema_version`, a rubric with fewer than two levels, more than one **Other label** in a choice decision, or a missing model.

## 3. Results

```python
result = sdk.decide(text, decisions=["route", "refund_flag", "urgency"])
```

- **FR-3.1** One call runs the named decisions on a shared translation. With no names given it runs every decision in the config. `decide_batch(texts, decisions=...)` handles many inputs.
- **FR-3.2** `ChoiceResult`: `selected_key`, `probabilities` (keyed by the developer's labels), `prediction_set`, `confidence`, `uncertain`.
- **FR-3.3** `BinaryResult`: `value`, `probability_true`, `confidence`. No `uncertain` field.
- **FR-3.4** `ScoreResult`: `selected_key` (the developer's level text), `expected_score`, `probabilities` (a dict keyed by the developer's rubric level text, converted from the library's list), `confidence`, `entropy` (normalised), `uncertain`.
- **FR-3.5** `result.intermediate_english` is `None` unless the debug flag is on. `result.errors` is keyed by decision name and is empty on success.
- **FR-3.6** Failure handling: a language identification, translation or model-load failure raises a typed exception naming the stage, and the SDK never decides on untranslated text unless identification said English. A single decision failing does not cancel the others, and its error appears in `result.errors`.
- **FR-3.7** The debug flag is set on the SDK instance and can be overridden per call.

## 4. Uncertainty

- **FR-4.1** **Choice decision**: the **Other label** is a label the developer marks `uncertain: true`. When it wins, the result has `uncertain: true`. At most one per decision. It stands for requests that fit none of the other labels.
- **FR-4.2** **Binary decision**: no uncertainty signal.
- **FR-4.3** **Scoring decision**: **Score entropy** is the Shannon entropy of the level probabilities divided by the log of the number of levels (0 to 1). The result is **Uncertain** when it exceeds **Max entropy**.
- **FR-4.4** The SDK ships a default **Max entropy**. A developer can set it by hand or fit it from a **Calibration dataset**. While no calibration is applied, **Trace metadata** carries `entropy_calibrated: false`.
- **FR-4.5** The SDK reports **Uncertain** and does nothing further. Handling it belongs to the embedding system.

## 5. Calibration and evaluation

- **FR-5.1** The **Calibration dataset** and the **Evaluation dataset** are separate files in the same `{input, expected}` format. `expected` is the correct choice label, yes/no, or score level, or `uncertain`.
- **FR-5.2** `calibrate(decision, dataset_path)` fits **Max entropy** by maximising F1, warns when the clear and uncertain groups overlap heavily, and returns the result. Writing it to a file is optional and done only on request. A hand-set `max_entropy` in the config always wins.
- **FR-5.3** `evaluate(dataset_path)` runs every row through the pipeline and reports three rates (correct, uncertain, wrong) plus per-stage p50 and p95 latency.

## 6. Acceptance targets

- **AT-1** Latency: 1 to 3 seconds per decision, p95 at or under 3 s. Measured end to end for one input (language identification, translation, decision), with models warm, on the backend the deployment uses, and one caller at a time. Cold start and config translation at load are excluded.
- **AT-2** Accuracy: at least 90% of committed (non-uncertain) decisions are correct. This is the priority target.
- **AT-3** Uncertain rate: at most 5% of the sample. A soft target that may slip. It is reported, and it does not block acceptance. If it conflicts with AT-2, AT-2 wins.
- **AT-4** Binary decisions cannot be uncertain, so they are the weak spot for AT-2. Where strictness matters, use a two-label choice decision with an **Other label**.

## 7. Models

- **FR-7.1** The default **Decision model** is EmbeddingGemma 2 Text 270M (`embeddinggemma-2-text-270m.litertlm`). A developer can use any model the Decision Maker supports (other EmbeddingGemma sizes, Gemma 4 E2B/E4B, Laya, GLiNER).
- **FR-7.2** The translator is Gemma 4 E2B through LiteRT-LM. The SDK calls LiteRT-LM and MediaPipe directly, and defines no stage protocols.
- **FR-7.3** Models are declared per backend in the config. Each model may carry an optional `sha256`, verified at load when set.
- **FR-7.4** The SDK never downloads a model implicitly. `fetch_models()` is an explicit Python call for development.
- **FR-7.5** Fail early: all three models are checked for existence and loadability when the SDK is constructed, even though loading is lazy.
- **FR-7.6** Backend selection per model: `backend: auto | cpu | gpu | npu`. With `auto`, the SDK tries NPU, then GPU, then CPU, attempting a backend only when a compatible model file for it is declared. CPU is the always-available last step. The winning backend is cached per model hash and device. A forced backend never falls back and fails early.
- **FR-7.7** Speculative decoding follows the backend: off on CPU, on for GPU. It uses `speculative_decoding_config`, not the deprecated `enable_speculative_decoding`.

## 8. Concurrency

- **FR-8.1** Assumption: none of the models is thread-safe. Each model instance has its own lock.
- **FR-8.2** EmbeddingGemma (decision step) and the language detector run on thread pools with one instance per worker. `decision_workers` defaults to `min(number of decisions, 4)`, `detector_workers` to 1. Instances are created lazily up to those sizes.
- **FR-8.3** The translator is one Gemma 4 `Engine` kept alive, behind a queue with one worker. Requests are translated one at a time.
- **FR-8.4** The system prompt is cached by building one base conversation holding it and cloning that conversation per request (`Conversation.clone()` copies message history and KV cache state). Each request gets a fresh clone, so requests never see each other's text.
- **FR-8.5** An opt-out flag sets all pools to 1, so a call runs its decisions one after another.
- **FR-8.6** Config translation at load goes through the same translator queue, one entry at a time.

## 9. Hooks

- **FR-9.1** `preprocess`: string in, string out, runs before **Language identification**.
- **FR-9.2** `postprocess_translation`: string in, string out, runs after translation and before the decisions.
- **FR-9.3** Trace redaction: a callable that scrubs **Trace data** before export. The default is none, and no hashing is applied.
- **FR-9.4** Before-decision and after-decision callbacks are read-only. They receive the outcome and cannot change it.

## 10. Observability

- **FR-10.1** The SDK emits OpenTelemetry spans. OpenTelemetry is an optional extra, and without it the SDK runs silently with no tracing.
- **FR-10.2** **Trace metadata** (always on, in clear, never hashed): decision kind, model names and hashes, backend used and failed steps, per-stage latency, language detected and the skip-or-translate verdict, cache hit or miss, `entropy_calibrated`, pool wait time, config version (hash), errors.
- **FR-10.3** **Trace data** (only when the debug flag is on): the input, the **Intermediate English**, and the **Decision** result.

## 11. Config changes at runtime

- **FR-11.1** `sdk.reload(config_path)` builds a new immutable snapshot of the config-derived state and swaps it in atomically. Nothing is mutated in place.
- **FR-11.2** A call captures the current snapshot when it starts and finishes on it.
- **FR-11.3** The new snapshot is built fully before the swap. If anything fails, `reload` raises and the old snapshot keeps serving.
- **FR-11.4** Models, pools and the translator queue are shared and not reloaded. Changes to `models:` or `concurrency:` are rejected with a clear error, and the developer builds a new instance.

## 12. Packaging and dependencies

- **FR-12.1** One installable package. Required dependencies are below. OpenTelemetry is an optional extra.
- **FR-12.2** Required, installed with the package:

  | Package | Import name | Used for | Version tested |
  |---|---|---|---|
  | `mediapipe` | `mediapipe` | Decision Maker (`mp.tasks.decision`) and `LanguageDetector` (`mp.tasks.text`) | 1.2.3 |
  | `litert-lm-api` | `litert_lm` | Translator (`Engine`, `Conversation`, `SpeculativeDecodingConfig`) | 0.19.2 |
  | `PyYAML` | `yaml` | Safe loading of the **Decision config** | 6.0.3 |

- **FR-12.3** Optional extra `decision-sdk[otel]`, needed only when tracing is used: `opentelemetry-api` and `opentelemetry-sdk` (1.42.1 tested). The embedding system picks its own exporter (for example `opentelemetry-exporter-otlp` for Langfuse or Phoenix).
- **FR-12.4** Python: 3.12 is the tested version. The minimum supported version is not yet verified.
- **FR-12.5** Pulled in by the required packages, not chosen by the SDK: `numpy` (2.3.5 tested) and `protobuf` (6.33.6) through `mediapipe`; `litert-lm-api` also brings `matplotlib`, `opencv-contrib-python`, `sounddevice`, `absl-py`, `flatbuffers` and `certifi`. These are heavy for a text-only SDK, and an embedding team with a strict dependency policy should review them.
- **FR-12.6** Not pip dependencies, supplied separately (see section 7): the model files (EmbeddingGemma 2 Text 270M, Gemma 4 E2B, `language_detector.tflite`). `fetch_models()` can download them on request.
- **FR-12.7** Platform: LiteRT-LM supports Linux, macOS and Windows (aarch64 and x86_64). Metal GPU is macOS only, so a Linux deployment will usually run on CPU unless a compatible GPU or NPU model file is declared.
- **FR-12.8** The versions above are the ones installed in the development environment. Lower bounds and upper bounds for each dependency are not yet verified and should be pinned after the measurement spike.

## Open items (not yet verified)

1. **Prefill and clone speed.** Does a base conversation actually prefill the system prompt before the first message, and is `clone()` cheaper than a fresh conversation? Not documented. Needs a timing test.
2. **Language detector on short and mixed text.** The docs say nothing. Test on about 20 real inputs and tune the 0.9 threshold.
3. **Translation within the 3 s budget on CPU.** Unmeasured. Also find the request rate at which the one-worker queue breaks the p95.
4. **Translation versus raw input.** The pipeline's premise is that translating first beats deciding on the raw multilingual text. EmbeddingGemma may already handle Vietnamese well. Compare both on a labelled set.
5. **Default Max entropy.** Any shipped value is a guess until calibrated.
6. **Backend probing cost.** Whether the Python API exposes backend availability is not documented. The try-down chain costs a model load per failed step.
7. **Model sharing across threads.** The not-thread-safe assumption is untested, and so is whether two `Engine` instances can coexist and what they cost.
8. **Dataset compatibility.** Whether the repo's `benchmark-generate` output can be reused as `{input, expected}` rows is unchecked.

**Measurement spike:** run the three stages on about 50 labelled real inputs on the target CPU and GPU backends. It answers items 1 to 4 and gives the baseline p50 and p95 per stage.
