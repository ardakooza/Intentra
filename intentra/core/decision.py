"""Candidate scoring, decision resolution, and decision tracing."""

from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from rapidfuzz import fuzz

from .entities import match_template
from .negation import (
    build_cues,
    find_cue_before,
    find_sentence_cue,
    find_suffix_negation,
    SUFFIX_NEGATION_LANGUAGES,
)
from .stem import stem_text
from .normalizer import BOUNDARY_WORDS, ParsedText, normalize, parse_text
from .registry import IntentDefinition, IntentRegistry, PatternDefinition

# Minimum per-word similarity (0-100) inside an accepted fuzzy match.
MIN_WORD_SIMILARITY = 50
# A stem match is slightly less certain than an exact one.
STEM_MATCH_CAP = 0.95


@dataclass(frozen=True)
class Candidate:
    intent: str
    confidence: float
    matched_pattern: str
    priority: int = 0
    match_type: str = "exact"
    negated: bool = False
    negation_cue: Optional[str] = None
    entities: Dict[str, Any] = field(default_factory=dict)
    from_context: bool = False
    group: Optional[str] = None


@dataclass(frozen=True)
class TraceStep:
    """One inspectable event in the decision process."""

    stage: str
    action: str
    details: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "action": self.action,
            "details": self.details,
        }


@dataclass(frozen=True)
class Decision:
    status: str
    intent: Optional[str] = None
    matched_pattern: Optional[str] = None
    confidence: float = 0.0
    candidates: Tuple[Candidate, ...] = ()
    trace: Tuple[TraceStep, ...] = ()
    negations: Tuple[Candidate, ...] = ()
    entities: Dict[str, Any] = field(default_factory=dict)
    follow_up: bool = False


@dataclass(frozen=True)
class _Evaluation:
    """How one pattern relates to the input."""

    similarity: float
    match_type: str  # "exact", "fuzzy" or "rejected"
    negation_cue: Optional[str] = None
    entities: Dict[str, Any] = field(default_factory=dict)


def _find_spans(pattern_words: Sequence[str], words: Sequence[str]) -> List[int]:
    """Start indexes where the pattern occurs as whole words."""
    size = len(pattern_words)
    target = tuple(pattern_words)
    return [
        start
        for start in range(len(words) - size + 1)
        if tuple(words[start:start + size]) == target
    ]


class DecisionEngine:
    def __init__(
        self,
        registry: IntentRegistry,
        fuzzy_threshold: float = 0.85,
        semantic_engine=None,
        semantic_threshold: float = 0.65,
        negation: bool = True,
        negation_cues: Optional[Iterable[str]] = None,
        classifier=None,
        classifier_threshold: float = 0.6,
        stemming: bool = False,
        language_aware: bool = False,
    ) -> None:
        if isinstance(fuzzy_threshold, bool) or not isinstance(fuzzy_threshold, (int, float)):
            raise TypeError("fuzzy_threshold must be a number")
        if not 0.0 <= float(fuzzy_threshold) <= 1.0:
            raise ValueError("fuzzy_threshold must be between 0.0 and 1.0")

        if isinstance(semantic_threshold, bool) or not isinstance(semantic_threshold, (int, float)):
            raise TypeError("semantic_threshold must be a number")
        if not 0.0 <= float(semantic_threshold) <= 1.0:
            raise ValueError("semantic_threshold must be between 0.0 and 1.0")

        self.registry = registry
        self.fuzzy_threshold = float(fuzzy_threshold)
        self.semantic_engine = semantic_engine
        self.semantic_threshold = float(semantic_threshold)
        self.classifier = classifier
        self.classifier_threshold = float(classifier_threshold)

        if not isinstance(negation, bool):
            raise TypeError("negation must be a boolean")
        if negation_cues is not None and isinstance(negation_cues, str):
            raise TypeError("negation_cues must be an iterable of strings, not a string")
        self.negation = negation
        self._cues = build_cues(negation_cues)
        self._negation_cues_extra = tuple(negation_cues) if negation_cues else ()
        self._cues_by_language: Dict[str, Any] = {}
        self.stemming = bool(stemming)
        self.language_aware = bool(language_aware)

    @staticmethod
    def _has_suffix_extension(pattern_tokens, window_tokens) -> bool:
        """True if a token is the other token plus 2+ extra characters.

        Such pairs (for example "kapat" vs "kapatma") are different words,
        not typos, so they must not be accepted as fuzzy matches.
        """
        for left, right in zip(pattern_tokens, window_tokens):
            if left == right:
                continue
            if (
                (left.startswith(right) or right.startswith(left))
                and abs(len(left) - len(right)) >= 2
            ):
                return True
        return False

    def _fuzzy_similarity(self, normalized_pattern: str, normalized_input: str) -> float:
        return self._fuzzy_match(normalized_pattern, normalized_input)[0]

    def _fuzzy_match(
        self, normalized_pattern: str, normalized_input: str
    ) -> Tuple[float, int]:
        """Best whole-word-window similarity and the word index where it starts between a pattern and the input.

        The pattern is compared with windows of consecutive input words
        (pattern length -1, +0, +1 words; the -1/+1 sizes only when the
        text length differs by at most one character, i.e. a spacing typo) using a full-string ratio. Unlike a
        substring score, a short input such as "play" no longer matches a
        longer pattern such as "play some music" with full confidence.
        """
        pattern_tokens = normalized_pattern.split()
        input_tokens = normalized_input.split()
        if not pattern_tokens or not input_tokens:
            return 0.0, 0

        count = len(pattern_tokens)
        sizes = {
            min(size, len(input_tokens))
            for size in (max(1, count - 1), count, count + 1)
        }

        best = 0.0
        best_start = 0
        for size in sizes:
            for start in range(len(input_tokens) - size + 1):
                window = input_tokens[start:start + size]
                if len(window) == count and self._has_suffix_extension(
                    pattern_tokens, window
                ):
                    continue
                # Aligned words must each be similar, so a short unrelated word
                # (for example "of" for "lock") cannot ride on a long shared tail.
                if len(window) == count and any(
                    fuzz.ratio(left, right) < MIN_WORD_SIMILARITY
                    for left, right in zip(pattern_tokens, window)
                ):
                    continue
                candidate_text = " ".join(window)
                # A different word count is only plausible for a missing or
                # extra space, which changes the length by one character.
                if (
                    len(window) != count
                    and abs(len(candidate_text) - len(normalized_pattern)) > 1
                ):
                    continue
                similarity = fuzz.ratio(normalized_pattern, candidate_text) / 100.0
                if similarity > best:
                    best = similarity
                    best_start = start
        return best, best_start

    def _score_pattern(self, normalized_input: str, normalized_pattern: str):
        if not normalized_pattern:
            return None

        if f" {normalized_pattern} " in f" {normalized_input} ":
            return 1.0, "exact"

        similarity = self._fuzzy_similarity(normalized_pattern, normalized_input)
        if similarity >= self.fuzzy_threshold:
            return similarity, "fuzzy"

        return similarity, "rejected"

    def _rules(self, language: Optional[str]):
        """Language rules: ``(negation cues, suffix negation, stemming)``."""
        if not self.language_aware or language is None:
            return self._cues, True, self.stemming
        if language not in self._cues_by_language:
            self._cues_by_language[language] = build_cues(
                self._negation_cues_extra, language
            )
        return (
            self._cues_by_language[language],
            language in SUFFIX_NEGATION_LANGUAGES,
            self.stemming or language == "tr",
        )

    def _cue_for_starts(
        self, parsed: ParsedText, starts: Sequence[int], cues=None
    ) -> Optional[str]:
        """Negation cue for a pattern found at ``starts``, or ``None``.

        A pattern is negated only when every occurrence is negated; one
        affirmative occurrence is enough to keep the intent.
        """
        if not self.negation or not starts:
            return None
        cues = []
        for start in starts:
            cue = find_cue_before(
                parsed.words, parsed.boundaries, start, cues or self._cues
            )
            if cue is None:
                return None
            cues.append(cue)
        return cues[0]

    def _evaluate(
        self, parsed: ParsedText, pattern: PatternDefinition, rules=None
    ) -> _Evaluation:
        cues, suffix_negation, stem = rules or (self._cues, True, self.stemming)
        if pattern.template is not None:
            matches = match_template(pattern.template, parsed, self.registry.entities)
            if not matches:
                return _Evaluation(0.0, "rejected")
            chosen = matches[0]
            cue = None
            if self.negation:
                for match in matches:
                    match_cue = find_cue_before(
                        parsed.words, parsed.boundaries, match.start, cues
                    )
                    if match_cue is None:
                        chosen, cue = match, None
                        break
                else:
                    cue = find_cue_before(
                        parsed.words, parsed.boundaries, chosen.start, cues
                    )
            return _Evaluation(1.0, "exact", cue, dict(chosen.values))

        normalized_pattern = normalize(pattern.value)
        pattern_words = tuple(normalized_pattern.split())

        starts = _find_spans(pattern_words, parsed.words)
        if starts:
            return _Evaluation(1.0, "exact", self._cue_for_starts(parsed, starts, cues))

        if self.negation and suffix_negation:
            suffix_hit = find_suffix_negation(pattern_words, parsed.words)
            if suffix_hit is not None:
                return _Evaluation(1.0, "exact", suffix_hit[1])

        similarity, start = self._fuzzy_match(normalized_pattern, parsed.normalized)
        if similarity >= self.fuzzy_threshold:
            return _Evaluation(
                similarity, "fuzzy", self._cue_for_starts(parsed, [start], cues)
            )

        if stem:
            # Compare word stems so inflected forms (kapatıyorum / kapat) match.
            stem_sim, stem_start = self._fuzzy_match(
                stem_text(normalized_pattern), stem_text(parsed.normalized)
            )
            stem_sim = min(stem_sim, STEM_MATCH_CAP)
            if stem_sim >= self.fuzzy_threshold:
                return _Evaluation(
                    stem_sim, "stem", self._cue_for_starts(parsed, [stem_start], cues)
                )
            similarity = max(similarity, stem_sim)

        return _Evaluation(similarity, "rejected")

    def segment_ranges(self, parsed: ParsedText) -> List[Tuple[int, int]]:
        """Split the input into clauses, as ``(start, end)`` word ranges.

        A clause ends at a clause boundary (comma, semicolon, sentence end...)
        or at a joining word such as ``and``/``then``. Words that belong to one
        registered pattern are never separated, so a pattern like
        ``"rock and roll"`` or ``"turn off, my computer"`` stays whole.
        """
        words = parsed.words
        count = len(words)

        protected_words = set()
        protected_breaks = set()

        def protect(start: int, end: int) -> None:
            protected_breaks.update(range(start + 1, end))
            protected_words.update(range(start, end))

        for definition in self.registry.all():
            for pattern in tuple(definition.patterns) + tuple(definition.follow_ups):
                if pattern.template is not None:
                    for match in match_template(
                        pattern.template, parsed, self.registry.entities
                    ):
                        protect(match.start, match.end)
                else:
                    pattern_words = tuple(normalize(pattern.value).split())
                    if pattern_words:
                        for start in _find_spans(pattern_words, words):
                            protect(start, start + len(pattern_words))

        ranges: List[Tuple[int, int]] = []
        current = 0
        for index in range(count):
            if words[index] in BOUNDARY_WORDS and index not in protected_words:
                if index > current:
                    ranges.append((current, index))
                current = index + 1
            elif (
                index in parsed.boundaries
                and index not in protected_breaks
                and index > current
            ):
                ranges.append((current, index))
                current = index
        if count > current:
            ranges.append((current, count))
        return ranges

    def decide(
        self,
        text: str,
        active_intent: Optional[str] = None,
        carried_entities: Optional[Dict[str, Any]] = None,
        groups: Optional[Iterable[str]] = None,
        language: Optional[str] = None,
    ) -> Decision:
        """Decide the intent of ``text``.

        ``active_intent`` and ``carried_entities`` come from a conversation
        context: when nothing else matches, the follow-up patterns of the
        active intent are tried and the carried entities are merged in.
        """
        trace = [
            TraceStep(
                stage="input",
                action="received",
                details={"text": text},
            )
        ]

        parsed = parse_text(text)
        normalized_input = parsed.normalized
        trace.append(
            TraceStep(
                stage="preprocessing",
                action="normalized",
                details={"normalized_text": normalized_input},
            )
        )

        if not normalized_input:
            trace.append(
                TraceStep(
                    stage="decision",
                    action="unknown",
                    details={"reason": "Input is empty after normalization."},
                )
            )
            return Decision(status="unknown", trace=tuple(trace))

        rules = self._rules(language)
        definitions = self.registry.all()
        if groups is not None:
            allowed = set(groups)
            definitions = tuple(d for d in definitions if d.group in allowed)

        decision = self._rank(parsed, text, definitions, trace, rules)
        if decision.status != "unknown":
            return decision
        if not active_intent:
            return self._classify(parsed, text, decision, trace, rules, allowed_groups=groups)

        follow_ups = self.registry.follow_up_definition(active_intent)
        if follow_ups is None:
            return self._classify(parsed, text, decision, trace, rules, allowed_groups=groups)

        trace.append(
            TraceStep(
                stage="context",
                action="follow_up_started",
                details={
                    "intent": active_intent,
                    "reason": "No intent matched; trying the follow-up patterns of the active intent.",
                },
            )
        )
        followed = self._rank(parsed, text, (follow_ups,), trace, rules)

        if followed.status == "unknown":
            trace.append(
                TraceStep(
                    stage="context",
                    action="follow_up_rejected",
                    details={
                        "intent": active_intent,
                        "reason": "No follow-up pattern matched.",
                    },
                )
            )
            return self._classify(
                parsed, text, Decision(status="unknown", trace=tuple(trace)),
                trace, rules, allowed_groups=groups,
            )

        if followed.status != "resolved":
            return Decision(
                status=followed.status,
                candidates=followed.candidates,
                negations=followed.negations,
                trace=tuple(trace),
            )

        carried = dict(carried_entities or {})
        merged = {**carried, **followed.entities}
        trace.append(
            TraceStep(
                stage="context",
                action="follow_up_matched",
                details={
                    "intent": followed.intent,
                    "pattern": followed.matched_pattern,
                    "carried_entities": carried,
                    "entities": dict(merged),
                },
            )
        )
        candidates = tuple(
            replace(
                candidate,
                from_context=True,
                entities=merged if index == 0 else candidate.entities,
            )
            for index, candidate in enumerate(followed.candidates)
        )
        return Decision(
            status="resolved",
            intent=followed.intent,
            matched_pattern=followed.matched_pattern,
            confidence=followed.confidence,
            candidates=candidates,
            trace=tuple(trace),
            negations=followed.negations,
            entities=merged,
            follow_up=True,
        )

    def _classify(
        self,
        parsed: ParsedText,
        text: str,
        fallback: Decision,
        trace: list,
        rules=None,
        allowed_groups=None,
    ) -> Decision:
        """Trained-classifier fallback, used when no pattern matched."""
        if self.classifier is None:
            return fallback

        allowed = set(allowed_groups) if allowed_groups is not None else None
        ranked = []
        for intent, probability in self.classifier.predict(text):
            definition = self.registry.get(intent)
            if definition is None:
                continue
            if allowed is not None and definition.group not in allowed:
                continue
            ranked.append((definition, probability))

        if not ranked:
            return fallback

        best, probability = ranked[0]
        trace.append(
            TraceStep(
                stage="classifier",
                action="predicted",
                details={
                    "intent": best.name,
                    "probability": round(probability, 4),
                    "threshold": self.classifier_threshold,
                },
            )
        )
        if probability < self.classifier_threshold:
            trace.append(
                TraceStep(
                    stage="classifier",
                    action="rejected",
                    details={"reason": "Probability is below classifier_threshold."},
                )
            )
            return Decision(
                status="unknown", trace=tuple(trace), negations=fallback.negations
            )

        cue = None
        if self.negation:
            cue = find_sentence_cue(
                parsed.words, parsed.boundaries, (rules or (self._cues,))[0]
            )
        candidate = Candidate(
            intent=best.name,
            confidence=round(probability, 4),
            matched_pattern="<classifier>",
            priority=best.priority,
            match_type="classifier",
            negated=cue is not None,
            negation_cue=cue,
            group=best.group,
        )
        if cue is not None:
            trace.append(
                TraceStep(
                    stage="negation",
                    action="detected",
                    details={
                        "intent": best.name,
                        "pattern": candidate.matched_pattern,
                        "cue": cue,
                        "reason": "The classified message is negated, so the intent is not selected.",
                    },
                )
            )
            return Decision(status="negated", negations=(candidate,), trace=tuple(trace))

        trace.append(
            TraceStep(
                stage="decision",
                action="resolved",
                details={
                    "intent": best.name,
                    "confidence": candidate.confidence,
                    "priority": best.priority,
                    "matched_pattern": candidate.matched_pattern,
                    "reason": "No pattern matched; the trained classifier selected this intent.",
                },
            )
        )
        return Decision(
            status="resolved",
            intent=best.name,
            matched_pattern=candidate.matched_pattern,
            confidence=candidate.confidence,
            candidates=(candidate,),
            trace=tuple(trace),
        )

    def _rank(
        self,
        parsed: ParsedText,
        text: str,
        definitions: Iterable[IntentDefinition],
        trace: list,
        rules=None,
    ) -> Decision:
        # Semantic embeddings are computed lazily, and only when exact/fuzzy
        # matching cannot accept a pattern.
        semantic_query_vector = None

        best_by_intent = []
        negated_by_intent = []

        for definition in definitions:
            trace.append(
                TraceStep(
                    stage="intent",
                    action="evaluation_started",
                    details={
                        "intent": definition.name,
                        "priority": definition.priority,
                    },
                )
            )
            best_match = None
            best_negated = None

            for pattern in definition.patterns:
                if pattern.template is None and not normalize(pattern.value):
                    trace.append(
                        TraceStep(
                            stage="pattern",
                            action="skipped",
                            details={
                                "intent": definition.name,
                                "pattern": pattern.value,
                                "reason": "Pattern is empty after normalization.",
                            },
                        )
                    )
                    continue

                evaluation = self._evaluate(parsed, pattern, rules)
                similarity = evaluation.similarity
                match_type = evaluation.match_type
                negation_cue = evaluation.negation_cue
                entities = evaluation.entities

                if (
                    match_type == "rejected"
                    and self.semantic_engine is not None
                    and pattern.template is None
                ):
                    if semantic_query_vector is None:
                        trace.append(
                            TraceStep(
                                stage="semantic",
                                action="analysis_started",
                                details={
                                    "model": self.semantic_engine.model_name,
                                    "threshold": self.semantic_threshold,
                                },
                            )
                        )
                        semantic_query_vector = self.semantic_engine.encode_query(text)

                    semantic_similarity = self.semantic_engine.similarity(
                        semantic_query_vector,
                        pattern.value,
                    )
                    if semantic_similarity >= self.semantic_threshold:
                        similarity = max(0.0, min(1.0, semantic_similarity))
                        match_type = "semantic"
                        if self.negation:
                            negation_cue = find_sentence_cue(
                                parsed.words,
                                parsed.boundaries,
                                (rules or (self._cues,))[0],
                            )
                        trace.append(
                            TraceStep(
                                stage="semantic",
                                action="matched",
                                details={
                                    "intent": definition.name,
                                    "pattern": pattern.value,
                                    "similarity": round(semantic_similarity, 4),
                                    "threshold": self.semantic_threshold,
                                    "weight": pattern.weight,
                                },
                            )
                        )
                    else:
                        trace.append(
                            TraceStep(
                                stage="semantic",
                                action="rejected",
                                details={
                                    "intent": definition.name,
                                    "pattern": pattern.value,
                                    "similarity": round(semantic_similarity, 4),
                                    "threshold": self.semantic_threshold,
                                    "reason": "Semantic similarity is below semantic_threshold.",
                                },
                            )
                        )

                if match_type == "rejected":
                    trace.append(
                        TraceStep(
                            stage="pattern",
                            action="rejected",
                            details={
                                "intent": definition.name,
                                "pattern": pattern.value,
                                "similarity": round(similarity, 4),
                                "threshold": self.fuzzy_threshold,
                                "weight": pattern.weight,
                                "reason": (
                                    "The pattern's slots could not be filled from the input."
                                    if pattern.template is not None
                                    else "Text similarity is below fuzzy_threshold."
                                ),
                            },
                        )
                    )
                    continue

                confidence = round(similarity * pattern.weight, 4)

                matched_details = {
                    "intent": definition.name,
                    "pattern": pattern.value,
                    "match_type": match_type,
                    "similarity": round(similarity, 4),
                    "weight": pattern.weight,
                    "confidence": confidence,
                }
                if negation_cue is not None:
                    matched_details["negated"] = True
                    matched_details["negation_cue"] = negation_cue
                trace.append(
                    TraceStep(
                        stage="pattern",
                        action="matched",
                        details=matched_details,
                    )
                )

                if entities:
                    trace.append(
                        TraceStep(
                            stage="entities",
                            action="extracted",
                            details={
                                "intent": definition.name,
                                "pattern": pattern.value,
                                "entities": dict(entities),
                            },
                        )
                    )

                candidate = Candidate(
                    intent=definition.name,
                    confidence=confidence,
                    matched_pattern=pattern.value,
                    priority=definition.priority,
                    match_type=match_type,
                    negated=negation_cue is not None,
                    negation_cue=negation_cue,
                    entities=dict(entities),
                    group=definition.group,
                )

                if candidate.negated:
                    if best_negated is None or candidate.confidence > best_negated.confidence:
                        best_negated = candidate
                elif (
                    best_match is None
                    or candidate.confidence > best_match.confidence
                ):
                    best_match = candidate

            if best_match is not None:
                best_by_intent.append(best_match)
                trace.append(
                    TraceStep(
                        stage="intent",
                        action="best_pattern_selected",
                        details={
                            "intent": definition.name,
                            "pattern": best_match.matched_pattern,
                            "confidence": best_match.confidence,
                            "priority": best_match.priority,
                        },
                    )
                )
            elif best_negated is not None:
                negated_by_intent.append(best_negated)
                trace.append(
                    TraceStep(
                        stage="negation",
                        action="detected",
                        details={
                            "intent": definition.name,
                            "pattern": best_negated.matched_pattern,
                            "cue": best_negated.negation_cue,
                            "reason": "The matched phrase is negated, so the intent is not selected.",
                        },
                    )
                )
            else:
                trace.append(
                    TraceStep(
                        stage="intent",
                        action="no_match",
                        details={"intent": definition.name},
                    )
                )

        negations = tuple(sorted(
            negated_by_intent,
            key=lambda candidate: (candidate.confidence, candidate.priority),
            reverse=True,
        ))

        if not best_by_intent and negations:
            trace.append(
                TraceStep(
                    stage="decision",
                    action="negated",
                    details={
                        "reason": "Every matching intent is negated.",
                        "negated_intents": [candidate.intent for candidate in negations],
                    },
                )
            )
            return Decision(status="negated", negations=negations, trace=tuple(trace))

        if not best_by_intent:
            trace.append(
                TraceStep(
                    stage="decision",
                    action="unknown",
                    details={
                        "reason": "No registered pattern met the matching threshold.",
                        "fuzzy_threshold": self.fuzzy_threshold,
                    },
                )
            )
            return Decision(status="unknown", trace=tuple(trace))

        ranked = tuple(sorted(
            best_by_intent,
            key=lambda candidate: (candidate.confidence, candidate.priority),
            reverse=True,
        ))

        trace.append(
            TraceStep(
                stage="ranking",
                action="candidates_ranked",
                details={
                    "candidates": [
                        {
                            "intent": item.intent,
                            "confidence": item.confidence,
                            "priority": item.priority,
                            "matched_pattern": item.matched_pattern,
                            "match_type": item.match_type,
                        }
                        for item in ranked
                    ],
                    "sort_order": [
                        "confidence descending",
                        "priority descending",
                    ],
                },
            )
        )

        top = ranked[0]
        confidence_tied = [
            candidate for candidate in best_by_intent
            if candidate.confidence == top.confidence
        ]
        if (
            len(confidence_tied) > 1
            and len({candidate.priority for candidate in confidence_tied}) > 1
        ):
            trace.append(
                TraceStep(
                    stage="priority",
                    action="tie_break_applied",
                    details={
                        "reason": "Candidates share the highest confidence; priority is used to rank them.",
                        "priorities": [
                            {"intent": item.intent, "priority": item.priority}
                            for item in confidence_tied
                        ],
                        "selected_intent": top.intent,
                    },
                )
            )

        tied = [
            candidate for candidate in ranked
            if candidate.confidence == top.confidence
            and candidate.priority == top.priority
        ]

        if len(tied) > 1:
            trace.append(
                TraceStep(
                    stage="decision",
                    action="ambiguous",
                    details={
                        "reason": "Top candidates have equal confidence and priority.",
                        "tied_intents": [candidate.intent for candidate in tied],
                    },
                )
            )
            return Decision(
                status="ambiguous",
                candidates=ranked,
                trace=tuple(trace),
                negations=negations,
            )

        trace.append(
            TraceStep(
                stage="decision",
                action="resolved",
                details={
                    "intent": top.intent,
                    "confidence": top.confidence,
                    "priority": top.priority,
                    "matched_pattern": top.matched_pattern,
                    "reason": (
                        "Highest confidence candidate selected; intent priority "
                        "resolved a confidence tie."
                        if len(confidence_tied) > 1
                        else "Highest confidence candidate selected."
                    ),
                },
            )
        )

        return Decision(
            status="resolved",
            intent=top.intent,
            matched_pattern=top.matched_pattern,
            confidence=top.confidence,
            candidates=ranked,
            trace=tuple(trace),
            negations=negations,
            entities=dict(top.entities),
        )
