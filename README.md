# Intentra

**An intent recognition and semantic understanding framework for AI agents.**

Intentra is a lightweight, modular framework that matches natural-language input to registered intents and returns a structured result. It currently combines normalized phrase matching, fuzzy matching, negation detection, entity and slot extraction, multi-intent detection, conversation context, weighted patterns, candidate ranking, and intent priority.

## Features

- **Simple API:** register intents and analyze text with a small interface.
- **Fuzzy matching:** tolerate small spelling differences with [RapidFuzz](https://github.com/rapidfuzz/RapidFuzz), compared on whole-word windows so short or partial input does not produce false matches.
- **Negation detection:** `"Don't turn off my computer"` is reported as negated instead of resolving to the intent.
- **Entity and slot extraction:** patterns such as `"call {contact}"` return the captured values as `result.entities`.
- **Multi-intent detection:** `analyze_all()` finds several intents in one sentence, in order.
- **Context awareness:** follow-up messages ("Her personal number") complete the previous intent and keep its entities.
- **Pattern weights:** assign different strengths to phrases belonging to the same intent.
- **Candidate ranking:** rank matched intents by their calculated confidence.
- **Intent priority:** break confidence ties using an explicit priority value.
- **Semantic matching (optional):** recognize paraphrases using multilingual sentence embeddings.
- **Trainable classifier:** `engine.train(...)` learns from labeled examples and handles messages no pattern matches.
- **Language detection (optional):** `result.language` reports the detected language.
- **Typo correction (optional):** words are corrected against your pattern vocabulary before matching.
- **Intent groups:** organize intents and restrict matching with `groups=[...]`.
- **Decision trace:** inspect how each decision was reached.
- **Duplicate registration warning:** re-registering an intent name emits a `UserWarning` before replacing it.
- **Structured output:** access results as Python objects, dictionaries, or JSON.
- **No LLM API required:** the core runs locally; semantic mode uses a local embedding model.

## Installation

```bash
pip install intentra
```

For local development:

```bash
git clone https://github.com/ardakooza/Intentra.git
cd Intentra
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

### How fuzzy matching works (since 0.6.0)

The pattern is compared with windows of consecutive words from the input, using a full-string similarity ratio. This has four consequences:

- **Partial input is not a full match.** Input such as `"play"`, `"a"` or `"turn off"` no longer matches `"play some music"` or `"turn off my computer"` with confidence `1.0`; their similarity is low and they are rejected. Register a shorter pattern if you want such input to match.
- **Word extensions are not typos.** If a word is another word plus two or more extra characters (for example Turkish `kapat` vs `kapatma`), the pair is treated as different words and is not matched fuzzily; [negation detection](#negation-detection) handles the Turkish negation case. One-character differences such as `of`/`off` or `computers`/`computer` are still accepted.
- **Spacing typos are tolerated.** A missing or extra space (`turnoff my computer`) still matches.

- **Every word must be similar.** In a same-length window each word has to be at least 50% similar to its pattern word, so a short unrelated word (`of`) cannot match `lock` just because the rest of the phrase is identical.

Exact matches are unchanged: a pattern that appears as whole words inside the input has a similarity of `1.0`.

## Negation detection

When the matched phrase is negated, Intentra does not resolve the intent. The negation is reported in the result instead (since 0.7.0, on by default).

```python
from intentra import Intentra

engine = Intentra()
engine.register("system.shutdown", ["turn off my computer"])

result = engine.analyze("Don't turn off my computer")

print(result.status)     # negated
print(result.intent)     # None
print(result.negated)    # True
print(result.negations[0].intent)         # system.shutdown
print(result.negations[0].negation_cue)   # don t
```

A phrase is negated when a cue appears up to four words before it, in the same clause. Built-in cues:

- English: `not`, `never`, `no need`, `cannot`, `don't`, `do not`, `doesn't`, `didn't`, `won't`, `can't`, `shouldn't`, `wouldn't`, `couldn't` (with or without the apostrophe).
- Turkish: `asla`, `sakın`, `hiçbir zaman`, and verb suffixes on the last word of a pattern of two or more words: `kapat` → `kapatma`, `kapatmayın`, `kapatmıyorum`, and similar forms.

**Scope.** A cue only applies to the clause it is in. Commas, semicolons, sentence ends, spaced dashes and the words `and`, `but`, `then` (and Turkish `ve`, `ama`, `sonra`) end a clause. So `"Don't lock my computer and turn off the lights"` resolves to the lights intent and reports the lock intent in `result.negations`. If the same phrase occurs both negated and affirmed, the intent stays affirmed.

**Statuses.** `negated` means every matching intent was negated. If some other intent still matches, the status is `resolved` (or `ambiguous`) and `result.negations` lists the negated ones.

```python
Intentra(negation=False)                       # turn detection off
Intentra(negation_cues=["no way", "no chance"])  # add your own cues
```

Semantic matches have no exact position, so they are negated only when a cue appears in a single-clause sentence. Detection is cue based: it does not understand double negation (`"don't not turn off"`) or negation that does not use a listed cue.

## Entities and slots

Put a slot in a pattern to capture part of the input. Captured values are returned in `result.entities`.

```python
engine = Intentra()
engine.register("call", ["call {contact}", "phone {contact}"])
engine.register("timer.set", ["set a timer for {minutes:number} minutes"])

result = engine.analyze("Call Ayşe's phone, please")
print(result.intent)     # call
print(result.entities)   # {'contact': "Ayşe's phone"}

print(engine.analyze("set a timer for 15 minutes").entities)   # {'minutes': 15}
```

| Slot | Captures |
| --- | --- |
| `{name}` or `{name:text}` | One or more words (up to 20). A slot at the end of a pattern takes everything to the end of the clause, minus trailing `please` / `lütfen`; a slot in the middle takes the fewest words that let the rest of the pattern match. |
| `{name:word}` | Exactly one word. |
| `{name:number}` | One whole number, returned as `int`. Number words such as `ten` are not recognized. |
| `{name:entity}` | A value from an entity registered with `register_entity`. |

Values keep the original capitalization and inner punctuation of the input. A free-text slot stops at a clause boundary or at `and`, `but`, `then` (Turkish `ve`, `ama`, `sonra`), so `"call mom and turn off the lights"` captures `mom`. Periods after `Dr`, `Mr`, `Mrs`, `Ms`, `Prof`, `St`, `Jr`, `Sr` do not end a clause.

### Registered entities

An entity is a set of values, optionally with synonyms. The canonical value is returned whichever synonym was used.

```python
engine.register_entity("room", {
    "living_room": ["living room", "salon"],
    "kitchen": ["kitchen"],
})
engine.register("light.off", ["turn off the {room:room} lights"])

print(engine.analyze("turn off the salon lights").entities)   # {'room': 'living_room'}
```

Register an entity before the patterns that use it; a pattern that names an unknown slot type raises `ValueError`. A plain list (`engine.register_entity("color", ["red", "dark blue"])`) uses each value as its own canonical value. Re-registering an entity emits a `UserWarning`.

### Rules and limits

- Slot patterns match literal words exactly: they do not use fuzzy or semantic matching.
- A pattern needs at least one literal word, a slot name can be used once per pattern, and a free-text slot cannot be followed directly by another slot (put a word between them or use `{name:word}`).
- Braces are reserved for slots; a malformed slot such as `"call {"` raises `ValueError`.
- A slot pattern that matches has confidence `1.0` times its weight, like an exact pattern. If another intent matches equally, use `priority` or weights to choose.
- Only the winning intent's entities are in `result.entities`. Every candidate and every negated match also carries its own `entities`.

## Multi-intent detection

`analyze_all()` finds every intent in a message. `analyze()` is unchanged and still returns a single result.

```python
engine = Intentra()
engine.register("system.lockdown", ["lock my computer"])
engine.register("environment.lights_off", ["turn off the lights"])

result = engine.analyze_all("Lock my computer and turn off the lights.")

print(result.status)   # multi
print(result.intents)  # ['system.lockdown', 'environment.lights_off']
```

The message is split into clauses at commas, semicolons, sentence ends, spaced dashes and joining words (`and`, `but`, `then`, `also`; Turkish `ve`, `ama`, `sonra`). Each clause is analyzed on its own, so negation, entities and priority work per clause. Words that belong to one registered pattern are never split, so a pattern such as `"rock and roll"` or `"turn off, my computer"` stays whole.

| Property | Meaning |
| --- | --- |
| `status` | `multi` (two or more intents), `resolved` (one), otherwise `ambiguous`, `negated` or `unknown`. |
| `intents` | Resolved intent names, in the order they were said. |
| `results` | The matching `IntentResult` objects (with `entities`, `confidence`, `trace`). |
| `segments` | Every clause in order, including clauses that did not resolve. |
| `negations` | Negated matches from all clauses. |

```python
for item in engine.analyze_all("Call my mom and set a timer for 10 minutes").results:
    print(item.intent, item.entities)
```

`result.explain()`, `result.to_dict()` and `result.to_json()` are available. Notes: the same intent said twice is returned twice; a clause that does not resolve is kept in `segments` but not in `intents`; a free-text slot stops at the joining word, so `"call mom and dad"` captures `mom`.

## Context awareness

A `Context` remembers the active intent of one conversation, so a short follow-up can complete it. Declare the follow-up patterns when you register the intent:

```python
from intentra import Intentra, Context

engine = Intentra()
engine.register(
    "call",
    ["call {contact}"],
    follow_ups=["her {kind} number", "his {kind} number", "the {kind} number"],
)

context = Context()

engine.analyze("Call my mom", context=context)
result = engine.analyze("Her personal number", context=context)

print(result.intent)      # call
print(result.entities)    # {'contact': 'my mom', 'kind': 'personal'}
print(result.follow_up)   # True
```

How it works:

- An intent that resolves becomes the **active intent** of the context, together with its entities.
- A message is analyzed normally first. Only if no intent matches, the `follow_ups` of the active intent are tried. A normal match (for example a new command) always wins, and a negated message stays negated.
- A matching follow-up resolves to the active intent. Its entities are merged into the carried ones; new values override old ones. `result.follow_up` is `True` and the candidate has `from_context=True`.
- The active intent stays active for `max_turns` following messages (default `3`). A follow-up or a new intent renews it; any other message uses up one turn.

```python
Context(max_turns=2, history_size=20)

context.intent      # active intent or None
context.entities    # copy of the carried entities
context.history     # recent turns: text, status, intent, entities, follow_up
context.reset()     # forget everything
context.to_dict()
```

Create one `Context` per user or session; the engine itself keeps no conversation state. `analyze_all(text, context=context)` works too: each clause counts as one turn. Follow-up patterns support slots and entities like normal patterns, and re-registering an intent replaces its follow-ups. Intentra does not resolve pronouns by itself (`"her"` is just a word in your follow-up pattern) and does not ask the question back; your agent decides what to say next.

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

## Trainable classifier

Patterns stay the primary mechanism. When no pattern matches, an optional classifier trained on your own examples can still pick an intent. It is pure Python and needs no extra dependency.

```python
engine.train(dataset="intents.json", epochs=10)
```

`dataset` is a JSON file path, a mapping `{"intent": ["example", ...]}` or a list of `{"text": ..., "intent": ...}` items. Every intent in it must already be registered. `train()` returns statistics (`examples`, `intents`, `epochs`, `loss`, `accuracy`).

```python
engine = Intentra(classifier_threshold=0.6)   # minimum probability, default 0.6
engine.save_model("model.json")
engine.load_model("model.json")
```

A classifier result has `match_type == "classifier"` and `matched_pattern == "<classifier>"`; its confidence is the predicted probability. Patterns, negation, follow-ups and `groups` all run first or apply as usual. Train with enough varied examples per intent: a handful of sentences gives weak probabilities.

### Training warnings and validation

`train()` emits a `UserWarning` for every intent with fewer than `min_examples` examples (default `5`; use `min_examples=0` to silence it). Pass `validation_split` to hold out part of every intent's examples; they are never trained on, and the returned statistics include a `validation` report:

```python
stats = engine.train("intents.json", epochs=20, validation_split=0.2)
print(stats["examples_per_intent"])
print(stats["validation"])          # EvaluationReport
```

At least one example of every intent always stays in the training set, and the split is reproducible through `seed`.

### Evaluating

`evaluate()` scores labeled examples (same formats as `train()`, one intent is enough) with a separate test set you did not train on:

```python
report = engine.evaluate("test.json")                    # whole engine
report = engine.evaluate("test.json", classifier_only=True)

print(report)               # readable summary
report.accuracy             # share of correct predictions
report.macro_f1             # F1 averaged over intents
report.per_intent           # precision, recall, f1, support per intent
report.confusion            # expected -> predicted -> count ("unknown" if unresolved)
report.top_confusions       # most frequent mix-ups
report.confusion_table()    # confusion matrix as text
report.errors               # up to 20 wrong examples
report.to_dict()
```

Without `classifier_only`, patterns, negation, stemming and the classifier all run, so the report reflects real behavior; a message that is not `resolved` counts as `unknown`. With `classifier_only`, `classifier_threshold` is applied.

## Language detection

```python
engine = Intentra(language_detection=True)
result = engine.analyze("ışıkları kapat")
print(result.language, result.language_confidence)   # tr 1.0
```

A small stopword and character heuristic for `en`, `tr`, `de`, `es` and `fr`; `language` is `None` when there is no evidence. It reports the language only and does not change matching.

## Typo correction

```python
engine = Intentra(typo_correction=True, typo_threshold=0.8)
engine.register("call", ["call {contact}"])
result = engine.analyze("calll Ayşe")
print(result.corrected_text)   # call Ayşe
print(result.corrections)      # ({'from': 'calll', 'to': 'call'},)
```

Words of four or more characters that are close to a word of your registered patterns, or to a value or synonym of an entity used in a pattern slot, are replaced before matching (`typo_entities=False` limits this to pattern words). This helps slot patterns, which do not use fuzzy matching. The first letter must match, and a word that is another word plus two or more characters (`kapat` / `kapatma`) is never corrected. Free-text slot values such as names are left alone unless they resemble one of those words.

## Intent groups

```python
engine.register("system.shutdown", ["turn off my computer"], group="system")
engine.register("environment.lights_off", ["turn off the lights"], group="home")

print(engine.groups())   # {'system': (...), 'home': (...)}
result = engine.analyze("turn off", groups=["home"])
print(result.group)
```

`groups=` also works with `analyze_all()`.

## Language-aware rules and Turkish stemming

```python
engine = Intentra(language_aware=True)   # choose rules from the detected language
engine = Intentra(stemming=True)         # always compare Turkish word stems
```

With `language_aware=True`, Intentra detects the language of each message and applies only that language's rules:

- **Negation cues:** only the detected language's built-in cues (`en`, `tr`, `de`, `es`, `fr`) plus your own `negation_cues`. For example, Turkish `asla` does not negate an English sentence.
- **Suffix negation** (`kapatma`, `kapatmıyorum`) is used for Turkish only.
- **Stemming** is switched on for Turkish.

Rules are applied only when detection confidence is at least `0.6`; otherwise (and when `language_aware` is off) every rule applies, as in earlier versions. `language_aware` does not add `result.language`; use `language_detection=True` for that.

Stemming compares the word stems of pattern and input after exact and fuzzy matching fail, so `"bilgisayarımı kapatıyorum"` matches the pattern `"bilgisayarı kapat"`. Such a match has `match_type == "stem"` and a confidence of at most `0.95`, so an exact match always ranks higher. The stemmer strips plural, possessive, case, tense and person suffixes, and **never removes a negation**: `kapatma` and `kapatmıyorum` stay unchanged and are handled by negation detection. The trained classifier also uses stems as features, so it generalizes across inflected forms without any setting.

The stemmer is a light rule-based one, not a full morphological analyzer; it can over- or under-stem rare words.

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

## Re-registering an intent

Intent names are unique. Registering a name that already exists replaces its patterns and priority, and Intentra emits a `UserWarning` so the replacement is not silent:

```python
engine.register(name="a", patterns=["foo bar"])
engine.register(name="a", patterns=["baz qux"])
# UserWarning: Intent 'a' is already registered; its patterns and priority
# were replaced by the new registration.
```

To treat the warning as an error, use `warnings.simplefilter("error", UserWarning)`; to silence it, filter it with the standard `warnings` module.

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
  "entities": {},
  "follow_up": false,
  "candidates": [
    {
      "intent": "system.shutdown",
      "confidence": 0.96,
      "matched_pattern": "turn off my computer",
      "match_type": "fuzzy",
      "priority": 10,
      "entities": {},
      "from_context": false
    }
  ],
  "negations": [],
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

`match_type` is `exact`, `fuzzy`, `stem`, `semantic` or `classifier`. Candidate confidence is the pattern weight multiplied by textual similarity. Exact matches have a similarity of `1.0`. `entities` holds the slot values of the selected intent. `negations` lists matches that were negated, each with its `negation_cue`. `follow_up` is `true` when a conversation context completed the previous intent.

## Result statuses

| Status | Meaning |
| --- | --- |
| `resolved` | One candidate wins by confidence and priority. |
| `ambiguous` | Multiple candidates share the highest confidence and priority. |
| `negated` | Every matching intent is negated (`intent` is `None`; see `negations`). |
| `unknown` | No registered pattern meets the matching threshold. |

## Development and tests

```bash
pip install -e ".[dev]"
pytest
```

## Changelog

### 0.9.3

- Typo correction now also fixes entity values and synonyms (`kithcen` -> `kitchen`) for entities used by a pattern slot. Turn it off with `typo_entities=False`.
- Packaging: project URLs, classifiers, keywords, `LICENSE`, `py.typed`, GitHub Actions CI (Python 3.9-3.13, build check) and a PyPI trusted-publishing workflow.

### 0.9.2

- `train()` warns about intents with fewer than `min_examples` examples, supports `validation_split`, and returns `examples_per_intent`.
- Added `report.confusion_table()`.
- Added `engine.evaluate()` and `EvaluationReport` (accuracy, macro F1, per-intent precision/recall/F1, confusion matrix, top confusions, errors).

### 0.9.1

- Added `language_aware=True`: negation cues, Turkish suffix negation and stemming are chosen from the detected language.
- Added `stemming=True` and a light Turkish stemmer that never removes a negation; new `match_type` value `stem`.
- The classifier now also uses word stems as features.
- `build_cues()` accepts a `language` argument.

### 0.9.0

- Added a trainable classifier: `train()`, `save_model()`, `load_model()`, `classifier_threshold`. It is a fallback used when no pattern matches (`match_type="classifier"`).
- Added optional language detection (`language_detection=True`, `result.language`).
- Added optional typo correction (`typo_correction=True`, `result.corrected_text`, `result.corrections`).
- Added intent groups: `register(group=...)`, `engine.groups()`, `analyze(..., groups=[...])`, `result.group`.
- New keys in `to_dict()` (`group`, `language`, `corrected_text`) appear only when set; default behavior is unchanged.

### 0.8.0

- Added multi-intent detection: `Intentra.analyze_all()` returns a `MultiIntentResult` with `intents`, `results`, `segments` and `negations`.
- Added conversation context: the new `Context` class, the `context=` argument of `analyze()` / `analyze_all()`, and `follow_ups=` when registering an intent. Results have a new `follow_up` field and candidates a `from_context` field.
- `to_dict()` / `to_json()` gained `follow_up` and `from_context` keys.
- `analyze()` behaves as before when no context is passed.

### 0.7.0

- Added negation detection (on by default). `"Don't turn off my computer"` now returns status `negated` with the negated intent in `result.negations`; use `Intentra(negation=False)` for the old behavior. Includes Turkish verb-suffix negation (`kapatma`).
- Added entity and slot extraction: `{name}`, `{name:word}`, `{name:number}` and registered entities (`register_entity`). Results have a new `entities` field.
- Fuzzy matching now also requires each word of a same-length window to be at least 50% similar, which fixes false matches such as `of my computer` for `lock my computer`.
- Patterns containing `{` or `}` are now parsed as slots; malformed slots raise `ValueError`.
- `to_dict()` and `to_json()` gained `entities` and `negations` keys, and `entities` inside each candidate.

### 0.6.0

- Fuzzy matching now compares whole-word windows instead of substrings. Short or partial input (`"a"`, `"play"`, `"turn off"`) no longer matches longer patterns with confidence `1.0`.
- Word extensions such as `kapat` / `kapatma` are no longer accepted as typos.
- Registering an existing intent name now emits a `UserWarning`.
- `__version__` and `pyproject.toml` are both `0.6.0`.

## Roadmap

Intentra is being developed incrementally. Planned components include:

- Custom classifier backends and model support.
- More languages for stemming and detection.
- Decision trace filtering.

Optional semantic matching, negation detection, entity extraction, multi-intent detection and conversation context are available.

## License

MIT
