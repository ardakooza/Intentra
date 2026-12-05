"""Public Intentra API."""

import random
import warnings
from collections import defaultdict
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple, Union

from .context import Context
from .core.decision import DecisionEngine, TraceStep
from .core.language import detect_language
from .core.typos import correct_words, vocabulary_from_patterns
from .core.entities import EntityRegistry
from .core.registry import IntentRegistry
from .core.normalizer import parse_text
from .result import IntentResult, MultiIntentResult, Segment
from .evaluation import EvaluationReport, build_report
from .engines.classifier import IntentClassifier, load_dataset
from .engines.semantic import SemanticEngine


# Minimum detection confidence before language-specific rules are applied.
LANGUAGE_RULE_CONFIDENCE = 0.6


class Intentra:
    """A lightweight intent recognition engine for AI agents."""

    def __init__(
        self,
        fuzzy_threshold: float = 0.85,
        semantic: bool = False,
        semantic_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        semantic_threshold: float = 0.65,
        negation: bool = True,
        negation_cues: Optional[Iterable[str]] = None,
        language_detection: bool = False,
        typo_correction: bool = False,
        typo_threshold: float = 0.8,
        typo_entities: bool = True,
        classifier_threshold: float = 0.6,
        language_aware: bool = False,
        stemming: bool = False,
    ) -> None:
        for name, value in (
            ("language_aware", language_aware),
            ("stemming", stemming),
            ("language_detection", language_detection),
            ("typo_correction", typo_correction),
            ("typo_entities", typo_entities),
        ):
            if not isinstance(value, bool):
                raise TypeError(f"{name} must be a boolean")
        for name, value in (
            ("typo_threshold", typo_threshold),
            ("classifier_threshold", classifier_threshold),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a number")
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be between 0.0 and 1.0")

        self.language_detection = language_detection
        self.language_aware = language_aware
        self.typo_correction = typo_correction
        self.typo_entities = typo_entities
        self.typo_threshold = float(typo_threshold)
        self.classifier_threshold = float(classifier_threshold)
        self._classifier: Optional[IntentClassifier] = None
        self._entities = EntityRegistry()
        self._registry = IntentRegistry(self._entities)
        semantic_engine = SemanticEngine(semantic_model) if semantic else None
        self._decision_engine = DecisionEngine(
            self._registry,
            fuzzy_threshold=fuzzy_threshold,
            semantic_engine=semantic_engine,
            semantic_threshold=semantic_threshold,
            negation=negation,
            negation_cues=negation_cues,
            stemming=stemming,
            language_aware=language_aware,
        )

    def register(
        self,
        name: str,
        patterns: Iterable[Union[str, dict]],
        priority: int = 0,
        follow_ups: Optional[Iterable[Union[str, dict]]] = None,
        group: Optional[str] = None,
    ) -> None:
        """Register an intent, its patterns, and its tie-break priority.

        ``follow_ups`` are patterns that only apply right after this intent was
        resolved in the same :class:`Context`, to complete missing information.
        ``group`` puts the intent in a named group (for example ``"system"``);
        use ``analyze(text, groups=[...])`` to restrict matching to groups.
        """
        self._registry.register(
            name=name,
            patterns=patterns,
            priority=priority,
            follow_ups=follow_ups,
            group=group,
        )

    def groups(self) -> Dict[str, Tuple[str, ...]]:
        """Group name -> names of the intents registered in it."""
        return self._registry.groups()

    def train(
        self,
        dataset,
        epochs: int = 10,
        learning_rate: float = 0.5,
        seed: int = 0,
        min_examples: int = 5,
        validation_split: float = 0.0,
    ) -> Dict[str, Any]:
        """Train the fallback classifier from labeled examples.

        ``dataset`` is a path to a JSON file, a mapping ``{intent: [texts]}``
        or a list of ``{"text": ..., "intent": ...}`` items. Every intent in
        the dataset must already be registered. The classifier is only used
        when no pattern matches.

        A ``UserWarning`` is emitted for every intent with fewer than
        ``min_examples`` examples (set it to ``0`` to silence this). With
        ``validation_split`` (for example ``0.2``) that share of each intent's
        examples is held out, never trained on, and scored: the statistics
        then include a ``validation`` report. Returns training statistics.
        """
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError("epochs must be a positive integer")
        if isinstance(min_examples, bool) or not isinstance(min_examples, int) or min_examples < 0:
            raise ValueError("min_examples must be a non-negative integer")
        if (
            isinstance(validation_split, bool)
            or not isinstance(validation_split, (int, float))
            or not 0.0 <= validation_split < 1.0
        ):
            raise ValueError("validation_split must be between 0.0 and 1.0 (exclusive)")

        pairs = load_dataset(dataset)
        unknown = sorted({i for _, i in pairs if self._registry.get(i) is None})
        if unknown:
            raise ValueError(
                "dataset uses intents that are not registered: " + ", ".join(unknown)
            )

        counts: Dict[str, int] = defaultdict(int)
        for _, intent in pairs:
            counts[intent] += 1
        for intent in sorted(counts):
            if counts[intent] < min_examples:
                warnings.warn(
                    f"Intent '{intent}' has only {counts[intent]} training "
                    f"example(s); at least {min_examples} are recommended for "
                    "reliable probabilities.",
                    UserWarning,
                    stacklevel=2,
                )
        missing = sorted(
            d.name for d in self._registry.all() if d.name not in counts
        )

        train_pairs, held_out = pairs, []
        if validation_split > 0.0:
            rng = random.Random(seed)
            train_pairs = []
            by_intent: Dict[str, list] = defaultdict(list)
            for pair in pairs:
                by_intent[pair[1]].append(pair)
            for intent in sorted(by_intent):
                items = by_intent[intent]
                rng.shuffle(items)
                # Keep at least one example of every intent for training.
                holdout = min(len(items) - 1, round(len(items) * validation_split))
                held_out.extend(items[:holdout])
                train_pairs.extend(items[holdout:])

        model = IntentClassifier()
        stats = model.train(train_pairs, epochs=epochs, learning_rate=learning_rate, seed=seed)
        self._set_classifier(model)

        stats["examples_per_intent"] = dict(sorted(counts.items()))
        if missing:
            stats["intents_without_examples"] = missing
        if held_out:
            stats["validation"] = self.evaluate(held_out, classifier_only=True)
        return stats

    def evaluate(self, dataset, classifier_only: bool = False) -> EvaluationReport:
        """Score the engine on labeled examples (same formats as ``train``).

        By default the whole engine is tested (patterns, negation, stemming,
        classifier); ``classifier_only=True`` tests the trained classifier
        alone, with ``classifier_threshold`` applied. A message that is not
        resolved counts as ``"unknown"``. Returns an
        :class:`~intentra.evaluation.EvaluationReport`.
        """
        if isinstance(dataset, list) and dataset and isinstance(dataset[0], tuple):
            pairs = list(dataset)
        else:
            pairs = load_dataset(dataset, min_intents=1)

        if classifier_only:
            if self._classifier is None:
                raise RuntimeError("the classifier has not been trained")
            classifier = self._classifier

            def predict(text: str):
                ranked = classifier.predict(text)
                if ranked and ranked[0][1] >= self.classifier_threshold:
                    return ranked[0][0]
                return None
        else:
            def predict(text: str):
                result = self.analyze(text)
                return result.intent if result.status == "resolved" else None

        return build_report(pairs, predict)

    def save_model(self, path: str) -> None:
        if self._classifier is None:
            raise RuntimeError("no trained classifier to save")
        self._classifier.save(path)

    def load_model(self, path: str) -> None:
        self._set_classifier(IntentClassifier.load(path))

    def _set_classifier(self, model: IntentClassifier) -> None:
        self._classifier = model
        self._decision_engine.classifier = model
        self._decision_engine.classifier_threshold = self.classifier_threshold

    def register_entity(
        self,
        name: str,
        values: Union[Iterable[str], Mapping[str, Iterable[str]]],
    ) -> None:
        """Register a named set of values that pattern slots can use.

        ``values`` is a list of values, or a mapping from each canonical value
        to its synonyms. Use it in a pattern as ``{slot:name}``.
        """
        self._entities.register(name, values)

    @staticmethod
    def _check_context(context: Optional[Context]) -> None:
        if context is not None and not isinstance(context, Context):
            raise TypeError("context must be an intentra.Context or None")

    def _analyze(
        self,
        text: str,
        context: Optional[Context],
        groups: Optional[Iterable[str]] = None,
    ) -> IntentResult:
        pre_trace = []
        corrected_text = None
        corrections: Tuple[Dict[str, str], ...] = ()
        analyzed = text

        if self.typo_correction:
            vocabulary = vocabulary_from_patterns(self._registry.vocabulary_patterns())
            if self.typo_entities:
                vocabulary = vocabulary | self._registry.entity_words()
            fixed, found = correct_words(
                parse_text(text), vocabulary, self.typo_threshold
            )
            if found:
                analyzed, corrected_text, corrections = fixed, fixed, tuple(found)
                pre_trace.append(
                    TraceStep(
                        stage="preprocessing",
                        action="typos_corrected",
                        details={"corrected_text": fixed, "corrections": found},
                    )
                )

        language, language_confidence = None, 0.0
        if self.language_detection or self.language_aware:
            language, language_confidence = detect_language(text)
            if self.language_detection:
                pre_trace.append(
                    TraceStep(
                        stage="language",
                        action="detected",
                        details={"language": language, "confidence": language_confidence},
                    )
                )
        rule_language = (
            language
            if self.language_aware and language_confidence >= LANGUAGE_RULE_CONFIDENCE
            else None
        )

        decision = self._decision_engine.decide(
            analyzed,
            active_intent=context.intent if context is not None else None,
            carried_entities=context.entities if context is not None else None,
            groups=groups,
            language=rule_language,
        )
        result = IntentResult(
            status=decision.status,
            intent=decision.intent,
            confidence=decision.confidence,
            matched_pattern=decision.matched_pattern,
            candidates=decision.candidates,
            trace=tuple(pre_trace) + tuple(decision.trace),
            negations=decision.negations,
            entities=decision.entities,
            follow_up=decision.follow_up,
            language=language if self.language_detection else None,
            language_confidence=language_confidence if self.language_detection else 0.0,
            corrected_text=corrected_text,
            corrections=corrections,
        )
        if context is not None:
            context._record(text, result)
        return result

    def analyze(
        self,
        text: str,
        context: Optional[Context] = None,
        groups: Optional[Iterable[str]] = None,
    ) -> IntentResult:
        """Analyze text and return ranked candidates with a decision trace.

        Pass the same ``context`` for every message of a conversation to let
        follow-up messages complete the previous intent. ``groups`` limits
        matching to intents registered in those groups.
        """
        self._check_context(context)
        return self._analyze(text, context, self._check_groups(groups))

    @staticmethod
    def _check_groups(groups):
        if groups is None:
            return None
        if isinstance(groups, str):
            raise TypeError("groups must be an iterable of strings, not a string")
        return tuple(groups)

    def analyze_all(
        self,
        text: str,
        context: Optional[Context] = None,
        groups: Optional[Iterable[str]] = None,
    ) -> MultiIntentResult:
        """Analyze a message that may contain several intents.

        The message is split into clauses (at commas, sentence ends and words
        such as ``and`` / ``then``) and every clause is analyzed on its own.
        With a ``context``, each clause counts as one turn.
        """
        self._check_context(context)
        groups = self._check_groups(groups)

        parsed = parse_text(text)
        segments = []
        for start, end in self._decision_engine.segment_ranges(parsed):
            segment_text = parsed.span_text(start, end)
            segments.append(
                Segment(
                    index=len(segments),
                    text=segment_text,
                    result=self._analyze(segment_text, context, groups),
                )
            )

        resolved = sum(1 for item in segments if item.result.status == "resolved")
        statuses = {item.result.status for item in segments}
        if resolved >= 2:
            status = "multi"
        elif resolved == 1:
            status = "resolved"
        elif "ambiguous" in statuses:
            status = "ambiguous"
        elif "negated" in statuses:
            status = "negated"
        else:
            status = "unknown"

        return MultiIntentResult(status=status, segments=tuple(segments))
