# decision-lite

**Customizable, embeddable "System 1" decisions that run on-device with [LiteRT](https://ai.google.dev/edge/litert).**

`decision-lite` (the Python package `decision-sdk`, nicknamed *DecisionLite*) turns a piece of text, in any language, into a fast structured decision: a yes/no, a choice among labels, or a score on a rubric. There is no LLM call per decision and no server. Everything runs in-process on small local models.

You describe the decisions in one YAML file. Your own domain knowledge goes into the wording of the questions. You call `sdk.decide(text)` and get back probabilities, a confidence, and an honest "uncertain" flag.

```python
from decision_sdk import DecisionLite

with DecisionLite("config.yaml") as sdk:
    result = sdk.decide("Đơn hàng của tôi giao trễ 3 ngày và tôi muốn hoàn tiền.")
    route = result.decisions["route"].result
    print(route.selected_key, route.probabilities, route.uncertain)
    # refund {'refund': 0.98, 'shipping': 0.001, ...} False
```

## Why "System 1"

A System 2 decision reasons step by step with a large language model: flexible, but slow, costly, and hard to make repeatable. A System 1 decision is a fast, intuitive judgment: it reads the input and picks, with no chain of thought. DecisionLite is built for the second kind. It is meant for the many small, repetitive judgments inside a larger system ("which team gets this?", "is this a refund request?", "how urgent is it?"), where a big model would be overkill and where you want the same input to give the same answer.

Because it is small and local, it can be **embedded** in your own application, an agent platform, or a pipeline.

## What it does

```
input ─► preprocess hook ─► language ID ─► translate to English (only if not English)
      ─► postprocess hook ─► decisions (binary / choice / score, run together) ─► result
```

- **Three kinds of decision**, all declared in YAML:
  - `binary`: does this condition hold? (probability, threshold)
  - `choice`: which one label fits? (probability per label, prediction set)
  - `score`: where does this fall on a rubric? (probability per level, expected score, entropy)
- **Any language in, English decisions out.** A small on-device translation model (Gemma 4 E2B, through LiteRT-LM) translates only when the language detector says the text is not English. You can also write your config in any language; each entry is translated once and cached.
- **Customizable without code.** Domain knowledge lives in the wording of a condition, a label description, or a rubric level, plus the translation system prompt (style, keywords, terminology). Nothing is injected into the input at request time.
- **Honest uncertainty.** A choice can include an "other" label marked `uncertain: true`. A score is flagged uncertain when its normalised entropy exceeds a threshold you can set by hand or **calibrate** from a labelled dataset.
- **Measurable.** `sdk.evaluate(dataset)` reports correct, uncertain and wrong rates and per-stage p50/p95 latency.
- **Built to be embedded.** Thread-safe model pools, an atomic hot `reload()` of the config, read-only hooks, always-on trace metadata, optional OpenTelemetry, a typed exception hierarchy, and a config you can build from a string with no file on disk.
- **Hardware backends.** `auto` tries NPU, then GPU, then CPU per model; you can also force one.

## How it works

| Stage | Model | Runtime |
|---|---|---|
| Language identification | `language_detector.tflite` (110 languages, includes `vi` and `en`) | MediaPipe `LanguageDetector` |
| Translation (non-English only) | Gemma 4 E2B (`gemma-4-E2B-it-gpu.litertlm`) | LiteRT-LM (`litert_lm.Engine`) |
| Decision | EmbeddingGemma 2 Text 270M (`embeddinggemma-2-text-270m.litertlm`, ~160 MB) | MediaPipe Decision Maker |

All selected decisions for one input are evaluated together in a single `evaluate_batch` call on the shared translation, and one failing decision never cancels the others. The decision model is small enough that a pool of instances is cheap to keep warm.

## Install

Requires Python 3.12 or newer.

```bash
pip install -e .                 # from this folder
pip install -e ".[otel]"         # optional OpenTelemetry tracing
```

| Package | Purpose | Tested with |
|---|---|---|
| `mediapipe` | Decision Maker and Language Detector | 1.2.3 |
| `litert-lm-api` | Translator engine and conversation | 0.19.2 |
| `PyYAML` | Config parsing | 6.0.3 |
| `numpy` | Numeric arrays | 2.3.5 |

### Model files (not included)

Model files are not pip dependencies and are **never downloaded implicitly**; they are not in this repository (they are large and have their own licenses). Download them yourself and point the config at them:

| Config key | File | Notes |
|---|---|---|
| `models.decision` (required) | `embeddinggemma-2-text-270m.litertlm` | from [litert-community/embeddinggemma-2-text-270m-litert-lm](https://huggingface.co/litert-community/embeddinggemma-2-text-270m-litert-lm) (Apache-2.0, not gated) |
| `models.translator` (optional) | `gemma-4-E2B-it-gpu.litertlm` | needed only if your text is not always English |
| `models.language_detector` (optional) | `language_detector.tflite` | needed only for `source_lang="auto"` |

Without a translator, pass `source_lang="en"` on every call. You can pin each file with an optional `*_sha256` that is verified at load.

## Quick start

Save as `config.yaml`:

```yaml
schema_version: "1"

translation:
  system_prompt: |
    You are a fast, accurate translator. Translate the following text into
    natural English, preserving domain terms. Output ONLY the translation.

models:
  translator: /path/to/gemma-4-E2B-it-gpu.litertlm
  decision: /path/to/embeddinggemma-2-text-270m.litertlm
  language_detector: /path/to/language_detector.tflite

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

  urgency:
    kind: score
    instructions: Rate how urgent the customer request is.
    rubric: [Low, Medium, High]
```

Run it:

```python
from decision_sdk import DecisionLite

with DecisionLite("config.yaml", debug=True) as sdk:
    result = sdk.decide("Where is my package?")          # runs every decision
    result = sdk.decide("Where is my package?", decisions=["route"], source_lang="en")

    print(result.intermediate_english)                    # only when debug=True
    for name, out in result.decisions.items():
        print(name, out.kind, out.error or out.result)
    print(result.errors, result.trace_metadata)
```

Build from a YAML string instead of a file with `YamlDeciderFactory(yaml_text).build()`.

## API at a glance

| Call | What it does |
|---|---|
| `DecisionLite(config, debug=False, max_entropy=None, enable_otel=False)` | Load models and build the pipeline (`config` is a path or a `DecisionConfig`) |
| `sdk.decide(text, decisions=None, debug=None, source_lang="auto")` | Run named decisions (default: all) on one input → `DecideResult` |
| `sdk.decide_batch(texts, decisions=None)` | Run many inputs |
| `sdk.calibrate(name, dataset)` / `sdk.set_max_entropy(name, v)` | Fit or set the uncertainty threshold for a score decision |
| `sdk.evaluate(dataset)` | Accuracy and latency report |
| `sdk.reload(config)` | Atomically swap in a new config; the old one keeps serving if it fails |
| `sdk.close()` | Release models and pools (also a context manager) |

Results are `BinaryResult`, `ChoiceResult` and `ScoreResult` (probabilities, confidence, `uncertain`), collected in a `DecideResult`. Errors are typed: `ConfigError`, `ModelError`, `TranslationError`, `DetectionError`, and the decision-stage error, all under `DecisionError`.

The full reference (every config key, result field, hook, concurrency setting and trace field) is in the developer manual: [`decision_sdk/README.md`](decision_sdk/README.md). The functional requirements are in [`decision_sdk.md`](decision_sdk.md).

## Tests

```bash
python -m pytest tests -q
```

Tests that need a real model skip themselves when the file is missing, so the suite runs on a machine without models (those tests are then skipped, not passed). The tests look for the models in a sibling folder `../embedding_model/` by default (the layout of the [GraphIndex](https://github.com/DTJ-Tran/GraphIndex) repo). Set `EMBEDDING_MODEL_PATH` (the decision model) or `DECISION_LITE_MODELS_DIR` (a folder holding both the translator and decision models) to use another location.

## Where this is used

DecisionLite is one of the deciders in [ladyGraph](https://github.com/DTJ-Tran/ladyGraph), the knowledge-graph index in the [GraphIndex](https://github.com/DTJ-Tran/GraphIndex) project, where a small decision model chooses between topics and concepts while walking the index. It is optional there and has no dependency on ladyGraph.

## Status and scope

Version 0.1.0. There is no command-line tool (every operation is a Python call, so a CLI can wrap them), and no model downloads.

## License

Apache-2.0. See [LICENSE](LICENSE). The model files you download have their own licenses.
