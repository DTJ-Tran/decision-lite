# DecisionLite SDK developer manual

DecisionLite is an embeddable, domain-agnostic Python SDK. It turns text in any language into a structured decision. It translates to English with LiteRT-LM, Gemma 4 E2B, then decides with the MediaPipe Decision Maker, EmbeddingGemma 2 Text 270M.

Every operation is a Python call. There is no CLI, but a CLI can wrap these calls later.

## 1. Installation

Install the SDK from its directory:

```bash
pip install -e .
```

Required runtime dependencies:

| Package | Import | Purpose | Version tested |
|---|---|---|---|
| `mediapipe` | `mediapipe` | Decision Maker and Language Detector | 1.2.3 |
| `litert-lm-api` | `litert_lm` | Translator, Engine and Conversation | 0.19.2 |
| `PyYAML` | `yaml` | Decision config parsing | 6.0.3 |
| `numpy` | `numpy` | Numeric arrays | 2.3.5 |

Install the optional tracing extra:

```bash
pip install "decision-sdk[otel]"
```

Model files are not pip dependencies. They are supplied separately, section 7, and must already exist at the paths declared in your config.

## 2. Five-minute quick start

Create a decision config YAML, for example `config.yaml`:

```yaml
schema_version: "1"

translation:
  system_prompt: |
    You are a fast, accurate translator. Translate the following text into
    natural English, preserving domain terms and polite register. Output ONLY
    the final translation.

language_detection:
  threshold: 0.9

models:
  translator: /path/to/gemma-4-E2B-it-gpu.litertlm
  decision: /path/to/embeddinggemma-2-text-270m.litertlm

backends:
  translator: gpu
  decision: cpu
  language_detector: cpu

concurrency:
  decision_workers: 4
  detector_workers: 1
  translator_workers: 1

decisions:
  refund_flag:
    kind: binary
    condition: The customer is requesting a refund or expressing dissatisfaction.
    threshold: 0.5

  route:
    kind: choice
    instructions: Route the customer request to the correct team.
    criteria:
      refund:
        description: A request to return goods, exchange, or a payment complaint.
      shipping:
        description: A question about delivery status, address, or ETA.
      tech_support:
        description: A login problem, application failure, or technical support.
      other:
        description: None of the above categories apply.
        uncertain: true

  # Multiple boolean questions are supported. Each is evaluated independently.
  refund_flag:
    kind: binary
    condition: The customer is requesting a refund or expressing dissatisfaction.
    threshold: 0.5

  angry_customer:
    kind: binary
    condition: The customer is angry or uses abusive language.
    threshold: 0.7

  # Multiple scoring questions are supported. Each has its own rubric.
  urgency:
    kind: score
    instructions: Rate how urgent the customer request is.
    rubric:
      - Low
      - Medium
      - High

  satisfaction:
    kind: score
    instructions: Rate how satisfied the customer seems.
    rubric:
      - Very dissatisfied
      - Dissatisfied
      - Neutral
      - Satisfied
      - Very satisfied
```

Then run it in Python:

```python
from decision_sdk import DecisionLite

sdk = DecisionLite("config.yaml", debug=True)

result = sdk.decide(
    "Đơn hàng của tôi giao trễ 3 ngày và tôi muốn hoàn tiền.",
    debug=True,
)

print("Intermediate English:", result.intermediate_english)

for name, out in result.decisions.items():
    if out.error:
        print(f"{name}: ERROR {out.error}")
        continue
    r = out.result
    print(f"{name} ({out.kind}):")
    print(f"  selected: {getattr(r, 'selected_key', getattr(r, 'value', None))}")
    print(f"  probabilities: {r.probabilities}")
    print(f"  confidence: {r.confidence}")
    print(f"  uncertain: {getattr(r, 'uncertain', None)}")
    print(f"  errors: {result.errors}")

sdk.close()
```

Expected output:

```
Intermediate English: My order was delivered 3 days late, and I would like a refund.
refund_flag (binary): selected: True, probabilities: {...}, uncertain: None
route (choice): selected: refund, probabilities: {refund: 0.98, shipping: 0.001, ...}, uncertain: False
urgency (score): selected: High, probabilities: {Low: 0.1, Medium: 0.2, High: 0.7}, uncertain: True
errors: {}
```

## 3. Decision config reference

The config is a single YAML file read with a safe loader. Unknown keys are rejected. It carries a `schema_version`.

### Top-level keys

| Key | Required | Description |
|---|---|---|
| `schema_version` | Yes | Must be `"1"`. |
| `translation` | No | Translation stage settings, system prompt. |
| `language_detection` | No | Language ID threshold, default 0.9. |
| `models` | Yes | Path to the decision model (required). The translator and language-detector models are optional. Without a translator, pass `source_lang="en"` on every call. |
| `backends` | No | Per-model backend, auto, cpu, gpu, or npu, default auto. |
| `decisions` | Yes | The decisions to run, binary, choice, or score. |
| `domain_knowledge` | No | Free-form knowledge embedded in condition, criteria, or rubric wording. |
| `concurrency` | No | Pool sizes, decision_workers, detector_workers, translator_workers, serial. |
| `hooks` | No | Hook callable names, preprocess, postprocess_translation, trace_redaction. |

### Models

```yaml
models:
  translator: /path/to/gemma-4-E2B-it-gpu.litertlm
  translator_sha256: "<optional hex digest, verified at load>"
  decision: /path/to/embeddinggemma-2-text-270m.litertlm
  decision_sha256: "<optional hex digest>"
  language_detector: /path/to/language_detector.tflite
  language_detector_sha256: "<optional hex digest>"
```

The SDK verifies sha256 at load when you set it. A mismatch raises `ModelError`.

`models.translator` is optional. Leave it out when your text is already English. The SDK then loads no translator, config entries are used as written, and a call that needs translation raises `TranslationError`. Pass `source_lang="en"` on every call (section 4).

The SDK never downloads models implicitly. `fetch_models()` is an explicit developer hook.

The SDK checks all three models for existence and loadability at construction.

### Backends

```yaml
backends:
  translator: gpu
  decision: cpu
  language_detector: cpu
```

With `auto`, the SDK tries NPU, then GPU, then CPU. It attempts a backend only when a compatible model file is declared. CPU is the always-available last step. A forced backend never falls back and fails early.

Speculative decoding is off on CPU and on for GPU. It uses `speculative_decoding_config`.

### Decisions

Each decision mirrors the MediaPipe Decision Maker question fields.

A binary decision tests a condition yes/no:

```yaml
refund_flag:
  kind: binary
  condition: The customer is requesting a refund or expressing dissatisfaction.
  threshold: 0.5
  temperature: 0.0
  normalize_prior: false
```

A choice decision picks one label from a set:

```yaml
route:
  kind: choice
  instructions: Route the customer request to the correct team.
  criteria:
    refund:
      description: A request to return goods, exchange, or a payment complaint.
    shipping:
      description: A question about delivery status, address, or ETA.
    tech_support:
      description: A login problem, application failure, or technical support.
    other:
      description: None of the above categories apply.
      uncertain: true
  scoring_mode: 0
  temperature: 0.0
  normalize_prior: false
```

A scoring decision rates text on a rubric:

```yaml
urgency:
  kind: score
  instructions: Rate how urgent the customer request is.
  rubric:
    - Low
    - Medium
    - High
  temperature: 0.0
```

### Config entries in any language

Config entries may be written in any language. The SDK translates each entry with the SLM at load and caches the English config:

- `<field>_en` supplies a manual English version and takes priority.
- `translate: false` opts an entry out.
- The cache key is the hash of source text, translation system prompt, and translator model file. Editing any of the three regenerates the entry.

### Concurrency

```yaml
concurrency:
  decision_workers: 4
  detector_workers: 1
  translator_workers: 1
  serial: false
```

A model instance is used by one call at a time. The decision model and the language detector each have a pool of a fixed number of instances (`decision_workers`, `detector_workers`). An instance is created on first use and then lent to whichever thread calls, so a new thread never loads its own copy of the model. When every instance is busy, a call waits for one to come back. See `pool.py`.

Each instance holds a model in memory (about 160 MB for EmbeddingGemma) and takes seconds to load, so a larger pool costs memory and start-up time. One instance already serves many threads, and on a CPU a pool of one is not slower than several threads sharing a model, so raise `decision_workers` only after measuring a gain.

The translator is one Gemma 4 `Engine` behind a single-worker queue.

`serial: true` sets all pools to 1.

`decision_workers` defaults to `min(number of decisions, 4)`. `detector_workers` defaults to 1. For a config with many decisions this default creates up to four instances when the SDK starts, so set `decision_workers: 1` if one instance is enough.

`close()` closes every pooled instance.

## 4. Core api

### `DecisionLite(config_path, debug=False, max_entropy=None, enable_otel=False)`

```python
from decision_sdk import DecisionLite

sdk = DecisionLite("config.yaml", debug=True)
```

`config_path` can also be a `DecisionConfig`, so a config built in memory needs no file. `load_config_from_string(yaml_text)` validates YAML text with the same rules as `load_config`, and `YamlDeciderFactory(yaml_text).build()` returns a `DecisionLite` from it. `sdk.reload(...)` accepts a `DecisionConfig` too.

The `debug` flag returns `intermediate_english` and trace data. You can override it per call.

`max_entropy` sets the default Max entropy for scoring decisions.

`enable_otel` enables OpenTelemetry tracing, an optional extra.

### `sdk.decide(text, decisions=None, debug=None, source_lang="auto")` returns `DecideResult`

Run named decisions on a shared translation. With no names, it runs every decision in the config.

You can run any number of scoring decisions and boolean decisions together. The SDK evaluates all selected questions in a single MediaPipe `evaluate_batch` call, so a choice, several scoring decisions, and several boolean decisions share the same translated input:

```python
result = sdk.decide("I want a refund.", decisions=["refund_flag", "route"])

print(result.intermediate_english)   # None unless debug
for name, out in result.decisions.items():
    print(name, out.kind, out.result, out.error)
print(result.errors)                 # empty on success
print(result.trace_metadata)         # always-on trace metadata
```

A single decision failing does not cancel the others. Its error appears in `result.errors` while the remaining decisions still return results.

### `sdk.decide_batch(texts, decisions=None)` returns `list[DecideResult]`

Run many inputs through the pipeline.

### `sdk.debug`

Get or set the debug flag. You can override it per call through `decide(..., debug=...)`.

### `sdk.config_version`

A hash of the config-derived state. It changes when the config or its translated entries change.

### `sdk.reload(config_path)` performs an atomic config swap

Builds a new immutable snapshot fully before swapping it in. On failure the old snapshot keeps serving and `reload` raises. Changes to `models` or `concurrency` are rejected. Build a new instance instead.

```python
sdk.reload("config_v2.yaml")
```

### `sdk.set_max_entropy(decision_name, value)`

Set Max entropy for a scoring decision. A hand-set value always wins over calibration.

### `sdk.close()`

Release models, pools, and the translator. You can also use the SDK as a context manager:

```python
with DecisionLite("config.yaml") as sdk:
    result = sdk.decide("...")
```

## 5. Result types

### `BinaryResult`

| Field | Meaning |
|---|---|
| `value` | Whether the condition holds. |
| `probability_true` | Probability the condition is true. |
| `confidence` | Confidence of the outcome. |

Binary decisions have no uncertainty signal.

### `ChoiceResult`

| Field | Meaning |
|---|---|
| `selected_key` | The developer's label key that won. |
| `probabilities` | Probability keyed by developer's label. |
| `prediction_set` | Labels that remain plausible. |
| `confidence` | Confidence of the selected label. |
| `uncertain` | True when the Other label won. |

### `ScoreResult`

| Field | Meaning |
|---|---|
| `selected_key` | The developer's rubric level text that won. |
| `expected_score` | The expected mean score. |
| `probabilities` | Probability keyed by rubric level text. |
| `confidence` | Confidence of the selected level. |
| `entropy` | Normalised Shannon entropy from 0 to 1. |
| `uncertain` | True when entropy exceeds Max entropy. |

### `DecideResult`

| Field | Meaning |
|---|---|
| `intermediate_english` | The translated text, or `None` unless debug. |
| `decisions` | Mapping of decision name to `DecisionOutput`. |
| `errors` | Decision name to error string, empty on success. |
| `trace_metadata` | Always-on trace metadata. |

## 6. Language identification and translation

The pipeline runs: input, preprocess hook, language identification, translation if not English, postprocess_translation hook, decisions, result.

Language identification uses MediaPipe `LanguageDetector`. The SDK skips translation only when the detector reports `en` above the confidence threshold, which defaults to 0.9.

Short inputs, mixed text, unknown codes, and every non-`en` code, including romanised variants such as `hi-Latn`, are translated.

The caller can override per call with `source_lang="en"` to force a skip or `"auto"` to use detection. Any other value raises `ValueError`. `decide_batch` and the module-level `decide` take the same argument. With `source_lang="en"` the trace shows `translation_verdict: skipped` and `language_detected: "en (source_lang)"`.

Translation is invisible by default. The SDK returns `intermediate_english` only when the debug flag is on.

The developer customises the translation system prompt from the config.

## 7. Uncertainty

A label marked `uncertain: true` is the Other label. When it wins, the result has `uncertain: true`. There is at most one Other label per decision.

Binary decisions have no uncertainty signal. For strictness, use a two-label choice decision with an Other label instead.

A scoring decision is Uncertain when its entropy exceeds Max entropy. Entropy is Shannon entropy divided by log(num levels), which runs from 0 to 1.

The SDK ships a default Max entropy. A developer can set it by hand or fit it from a calibration dataset. Until calibration is applied, trace metadata carries `entropy_calibrated: false`.

The SDK reports Uncertain and does nothing further. Handling it belongs to the embedding system.

## 8. Calibration and evaluation

Datasets use the same `{input, expected}` format. `expected` is the correct choice label, yes/no, score level, or `uncertain`. The calibration dataset and evaluation dataset are separate files.

### `sdk.calibrate(decision_name, dataset_path, max_entropy_candidates=...)`

Fit Max entropy for a scoring decision by maximising F1. The SDK warns when the clear and uncertain groups overlap heavily. It returns a `CalibrationResult`. Writing it to a file is optional and done only on request. A hand-set `max_entropy` in the config always wins.

```python
cal = sdk.calibrate("urgency", "calibration.jsonl")
print(cal.max_entropy, cal.f1, cal.overlap_warning)
sdk.set_max_entropy("urgency", cal.max_entropy)
```

### `sdk.evaluate(dataset_path, decisions=...)`

Run every row through the pipeline and report correct, uncertain, and wrong rates plus per-stage p50 and p95 latency.

```python
ev = sdk.evaluate("evaluation.jsonl")
print(f"correct={ev.correct:.2%} uncertain={ev.uncertain:.2%} wrong={ev.wrong:.2%}")
print(ev.per_stage_p50_ms, ev.per_stage_p95_ms)
```

Acceptance targets are reported, not enforced:

- at least 90% of committed, non-uncertain decisions are correct. This is the priority target.
- at most 5% uncertain. This is a soft target that may slip.

## 9. Hooks

Hooks are read-only callbacks. They receive a value and return a value. They cannot change the decision outcome.

| Hook | When it runs |
|---|---|
| `preprocess` | Before language identification, string in and string out. |
| `postprocess_translation` | After translation and before decisions. |
| `trace_redaction` | Scrubs trace data before export. The default is none. |

Configure hooks by name in the config. Use a dotted path `module:func` or `module.func`:

```yaml
hooks:
  preprocess: mymodule.strip_pii
  postprocess_translation: mymodule.normalize_whitespace
  trace_redaction: mymodule.redact_trace
```

The SDK resolves `__import__(module)` and `getattr(module, func)`.

## 10. Observability

Trace metadata is always on, in clear, and never hashed. It covers decision kind, model names and hashes, backend used, per-stage latency, language detected and the skip-or-translate verdict, cache hit or miss, `entropy_calibrated`, pool wait time, config version, and errors. Access it through `result.trace_metadata`.

Trace data appears only when debug is on. It covers the input, the intermediate English, and the decision result. Access it through `result.intermediate_english` and `result.decisions`.

OpenTelemetry is an optional extra. Without it the SDK runs silently with no tracing. Enable it with `enable_otel=True` and install `decision-sdk[otel]`. The embedding system picks its own exporter.

## 11. Config changes at runtime

`sdk.reload(config_path)` builds a new immutable snapshot and swaps it in atomically.

Nothing is mutated in place. A call captures the current snapshot when it starts and finishes on it.

The SDK builds the new snapshot fully before the swap. If anything fails, `reload` raises and the old snapshot keeps serving.

Models, pools, and the translator queue are shared and not reloaded. Changes to `models` or `concurrency` are rejected. Build a new instance.

## 12. Error handling

A language identification, translation, or model-load failure raises a typed exception that names the stage. The SDK never decides on untranslated text unless identification said English.

A single decision failing does not cancel the others. Its error appears in `result.errors`.

Exception hierarchy:

```
DecisionError
├── ConfigError        # bad config
├── ModelError         # missing or unloadable model, sha256 mismatch
├── TranslationError   # translation stage failed
├── DetectionError     # language identification failed
└── DecisionLiteError  # decision-making stage failed
```

## 13. Packaging

`pyproject.toml` defines one installable package:

```toml
[project]
name = "decision-sdk"
dependencies = [
    "mediapipe>=1.2.3",
    "litert-lm-api>=0.19.2",
    "PyYAML>=6.0.3",
    "numpy>=2.3.5",
]

[project.optional-dependencies]
otel = [
    "opentelemetry-api>=1.42.1",
    "opentelemetry-sdk>=1.42.1",
]
```

Python 3.12 is the tested version. OpenTelemetry is an optional extra. Without it the SDK runs silently.

## 14. Full end-to-end example

```python
from decision_sdk import DecisionLite

with DecisionLite("config.yaml", debug=True) as sdk:
    texts = [
        "Đơn hàng của tôi giao trễ 3 ngày và tôi muốn hoàn tiền.",
        "Where is my package?",
        "I can't log in to my app.",
    ]
    for text in texts:
        result = sdk.decide(text, debug=True)
        print(f"Input: {text}")
        print(f"  EN: {result.intermediate_english}")
        for name, out in result.decisions.items():
            if out.error:
                print(f"  {name}: ERROR {out.error}")
            else:
                r = out.result
                print(f"  {name}: {r.selected_key} (uncertain={getattr(r,'uncertain',None)})")
        print(f"  errors: {result.errors}")
        print()
```

Run tests:

```bash
python -m pytest tests/ -q
```

Integration tests exercise the real models and take a few minutes. Unit tests run in under a second.

## 15. What is out of scope for now

A command-line tool is out of scope. Every operation is a Python call, and a CLI can wrap these calls later.

Model downloads are out of scope. `fetch_models()` is an explicit developer hook. The SDK never downloads implicitly.
