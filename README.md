# Intentra

**An intent recognition and semantic understanding framework for AI agents.**

Intentra is a lightweight, modular framework that matches natural-language input to registered intents and returns a structured result. It currently combines normalized phrase matching, fuzzy matching, weighted patterns, candidate ranking, and intent priority.

## Features

- **Simple API:** register intents and analyze text with a small interface.
- **Fuzzy matching:** tolerate small spelling differences with [RapidFuzz](https://github.com/rapidfuzz/RapidFuzz).
- **Pattern weights:** assign different strengths to phrases belonging to the same intent.
- **Candidate ranking:** rank matched intents by their calculated confidence.
- **Intent priority:** break confidence ties using an explicit priority value.
- **Semantic matching (optional):** recognize paraphrases using multilingual sentence embeddings.
- **Decision trace:** inspect how each decision was reached.
- **Structured output:** access results as Python objects, dictionaries, or JSON.
- **No LLM API required:** the core runs locally; semantic mode uses a local embedding model.

## Installation

```bash
pip install intentra
```

For local development:

```bash
git clone https://github.com/YOUR_USERNAME/intentra.git
cd intentra
pip install -e ".[dev]"
```

## Quick start

```python
from intentra import Intentra

engine = Intentra()

engine.register(
    name="system.shutdown",
    patterns=[
        "turn off my computer",
        "shut down the computer"
    ]
)

result = engine.analyze(
    "I want to turn off my computer"
)

print(result)
```

## Fuzzy matching

Intentra uses RapidFuzz to detect close phrase matches when an exact phrase is not found. The default threshold is `0.85` (85%).

```python
from intentra import Intentra

engine = Intentra(fuzzy_threshold=0.85)

engine.register(
    name="system.shutdown",
    patterns=["turn off my computer"]
)

result = engine.analyze("I want to turn of my computer")
print(result)
```

Increase the threshold to make matching stricter; decrease it to accept more variation. Fuzzy matching is not semantic understanding: it detects textual similarity and may not recognize unrelated wording with the same meaning.



## Semantic intent engine

Semantic matching can recognize related meanings even when the input does not share the same words as a registered pattern. It uses sentence embeddings and cosine similarity.

Install the optional dependency:

```bash
pip install "intentra[semantic]"
```

Enable semantic matching explicitly:

```python
from intentra import Intentra

engine = Intentra(
    semantic=True,
    semantic_threshold=0.65
)

engine.register(
    name="environment.increase_temperature",
    patterns=[
        "increase the room temperature",
        "make the room warmer"
    ]
)

result = engine.analyze("I am freezing in here")
print(result)
print(result.explain())
```

By default, semantic mode uses the multilingual model `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`. The model is loaded lazily on the first analysis that needs semantic matching. The first run may download model files; subsequent runs can reuse the local cache.

You can select another Sentence Transformers model:

```python
engine = Intentra(
    semantic=True,
    semantic_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    semantic_threshold=0.65
)
```

`semantic_threshold` is a cosine-similarity threshold between `0.0` and `1.0`. Higher values are stricter; lower values accept more distant meanings and may increase false positives. Tune it against examples from your target domain.

Semantic matching is a fallback: exact and fuzzy matches are evaluated first. If neither reaches its threshold, the semantic engine compares the input with registered patterns. The selected pattern's weight is multiplied by its semantic similarity, and the resulting candidate enters the same ranking and priority process.

Semantic mode is opt-in. The base installation does not install Sentence Transformers or download a model.

## Pattern weights

Patterns can be plain strings (default weight: `1.0`) or dictionaries with a `value` and `weight`.

```python
engine.register(
    name="system.shutdown",
    patterns=[
        {"value": "shut down my computer", "weight": 1.0},
        {"value": "turn it off", "weight": 0.6}
    ]
)
```

Weights must be between `0.0` and `1.0`. For each intent, Intentra keeps the highest-scoring matching pattern. For fuzzy matches, the pattern's weight is multiplied by the RapidFuzz similarity score.

## Intent priority

Set `priority` when registering an intent:

```python
engine.register(
    name="system.shutdown",
    patterns=["turn off my computer"],
    priority=10
)

engine.register(
    name="system.sleep",
    patterns=["put my computer to sleep"],
    priority=5
)
```

Confidence is the primary ranking factor. Priority is used only when candidates have the same confidence. If both confidence and priority are tied, the result is `ambiguous` rather than an arbitrary choice.



## Decision trace

Every `analyze()` result includes a structured `trace` that records how Intentra reached its decision. The trace is available as `result.trace` and is also included in `result.to_dict()` and `result.to_json()`.

```python
result = engine.analyze("I want to turn of my computer")

# Structured trace events
for step in result.trace:
    print(step.stage, step.action, step.details)

# Human-readable explanation
print(result.explain())
```

Trace events include:

- Input received and normalized text.
- Each pattern match, including exact/fuzzy type, similarity, weight, and calculated confidence.
- Rejected patterns and the threshold that rejected them.
- The best matching pattern selected for each intent.
- Candidate ranking and the values used to rank candidates.
- The final `resolved`, `ambiguous`, or `unknown` decision and its reason.

Decision tracing is enabled by default and does not require an LLM. It is an inspectable record of the current deterministic decision process, not a natural-language reasoning transcript.

## Result format

```json
{
  "status": "resolved",
  "intent": "system.shutdown",
  "confidence": 0.96,
  "matched_pattern": "turn off my computer",
  "candidates": [
    {
      "intent": "system.shutdown",
      "confidence": 0.96,
      "matched_pattern": "turn off my computer",
      "match_type": "fuzzy",
      "priority": 10
    }
  ],
  "trace": [
    {
      "stage": "input",
      "action": "received",
      "details": {
        "text": "I want to turn of my computer"
      }
    },
    {
      "stage": "decision",
      "action": "resolved",
      "details": {
        "intent": "system.shutdown",
        "confidence": 0.96,
        "priority": 10,
        "matched_pattern": "turn off my computer",
        "reason": "Highest confidence candidate selected."
      }
    }
  ]
}
```

`match_type` is `exact` or `fuzzy`. Candidate confidence is the pattern weight multiplied by textual similarity. Exact matches have a similarity of `1.0`.

## Result statuses

| Status | Meaning |
| --- | --- |
| `resolved` | One candidate wins by confidence and priority. |
| `ambiguous` | Multiple candidates share the highest confidence and priority. |
| `unknown` | No registered pattern meets the matching threshold. |

## Development and tests

```bash
pip install -e ".[dev]"
pytest
```

## Roadmap

Intentra is being developed incrementally. Planned components include:

- Trainable intent classifiers and custom model support.
- Context-aware intent analysis.
- Expanded multilingual processing.
- Decision trace filtering and evaluation tools.

Semantic matching, trainable classifiers, and contextual reasoning are not part of the current release.

## License

MIT
