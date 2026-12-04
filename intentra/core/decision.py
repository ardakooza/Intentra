"""Candidate scoring, decision resolution, and decision tracing."""

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from rapidfuzz import fuzz

from .normalizer import normalize
from .registry import IntentRegistry


@dataclass(frozen=True)
class Candidate:
    intent: str
    confidence: float
    matched_pattern: str
    priority: int = 0
    match_type: str = "exact"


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


class DecisionEngine:
    def __init__(
        self,
        registry: IntentRegistry,
        fuzzy_threshold: float = 0.85,
        semantic_engine=None,
        semantic_threshold: float = 0.65,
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
        """Best whole-word-window similarity between a pattern and the input.

        The pattern is compared with windows of consecutive input words
        (pattern length -1, +0, +1 words; the -1/+1 sizes only when the
        text length differs by at most one character, i.e. a spacing typo) using a full-string ratio. Unlike a
        substring score, a short input such as "play" no longer matches a
        longer pattern such as "play some music" with full confidence.
        """
        pattern_tokens = normalized_pattern.split()
        input_tokens = normalized_input.split()
        if not pattern_tokens or not input_tokens:
            return 0.0

        count = len(pattern_tokens)
        sizes = {
            min(size, len(input_tokens))
            for size in (max(1, count - 1), count, count + 1)
        }

        best = 0.0
        for size in sizes:
            for start in range(len(input_tokens) - size + 1):
                window = input_tokens[start:start + size]
                if len(window) == count and self._has_suffix_extension(
                    pattern_tokens, window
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
                best = max(best, similarity)
        return best

    def _score_pattern(self, normalized_input: str, normalized_pattern: str):
        if not normalized_pattern:
            return None

        if f" {normalized_pattern} " in f" {normalized_input} ":
            return 1.0, "exact"

        similarity = self._fuzzy_similarity(normalized_pattern, normalized_input)
        if similarity >= self.fuzzy_threshold:
            return similarity, "fuzzy"

        return similarity, "rejected"

    def decide(self, text: str) -> Decision:
        trace = [
            TraceStep(
                stage="input",
                action="received",
                details={"text": text},
            )
        ]

        normalized_input = normalize(text)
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

        # Semantic embeddings are computed lazily, and only when exact/fuzzy
        # matching cannot accept a pattern.
        semantic_query_vector = None

        best_by_intent = []

        for definition in self.registry.all():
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

            for pattern in definition.patterns:
                normalized_pattern = normalize(pattern.value)
                if not normalized_pattern:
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

                scored = self._score_pattern(normalized_input, normalized_pattern)
                similarity, match_type = scored

                if match_type == "rejected" and self.semantic_engine is not None:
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
                                "reason": "Text similarity is below fuzzy_threshold.",
                            },
                        )
                    )
                    continue

                confidence = round(similarity * pattern.weight, 4)

                trace.append(
                    TraceStep(
                        stage="pattern",
                        action="matched",
                        details={
                            "intent": definition.name,
                            "pattern": pattern.value,
                            "match_type": match_type,
                            "similarity": round(similarity, 4),
                            "weight": pattern.weight,
                            "confidence": confidence,
                        },
                    )
                )

                candidate = Candidate(
                    intent=definition.name,
                    confidence=confidence,
                    matched_pattern=pattern.value,
                    priority=definition.priority,
                    match_type=match_type,
                )

                if (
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
            else:
                trace.append(
                    TraceStep(
                        stage="intent",
                        action="no_match",
                        details={"intent": definition.name},
                    )
                )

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
        )
