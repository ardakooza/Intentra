"""Stable, JSON-compatible analysis result with decision trace."""

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .core.decision import Candidate, TraceStep


@dataclass(frozen=True)
class IntentResult:
    status: str
    intent: Optional[str] = None
    confidence: float = 0.0
    matched_pattern: Optional[str] = None
    candidates: Tuple[Candidate, ...] = ()
    trace: Tuple[TraceStep, ...] = ()
    negations: Tuple[Candidate, ...] = ()
    entities: Dict[str, Any] = field(default_factory=dict)
    follow_up: bool = False
    language: Optional[str] = None
    language_confidence: float = 0.0
    corrected_text: Optional[str] = None
    corrections: Tuple[Dict[str, str], ...] = ()

    @property
    def group(self) -> Optional[str]:
        """Group of the selected intent, or ``None``."""
        for candidate in self.candidates:
            if candidate.intent == self.intent:
                return candidate.group
        return None

    @property
    def negated(self) -> bool:
        """True if at least one matching intent was negated by the input."""
        return bool(self.negations)

    def to_dict(self) -> Dict[str, Any]:
        data = self._base_dict()
        if self.group is not None:
            data["group"] = self.group
        if self.language is not None:
            data["language"] = self.language
            data["language_confidence"] = self.language_confidence
        if self.corrections:
            data["corrected_text"] = self.corrected_text
            data["corrections"] = [dict(item) for item in self.corrections]
        return data

    def _base_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "intent": self.intent,
            "confidence": self.confidence,
            "matched_pattern": self.matched_pattern,
            "entities": dict(self.entities),
            "follow_up": self.follow_up,
            "candidates": [
                {
                    "intent": candidate.intent,
                    "confidence": candidate.confidence,
                    "matched_pattern": candidate.matched_pattern,
                    "match_type": candidate.match_type,
                    "priority": candidate.priority,
                    "entities": dict(candidate.entities),
                    "from_context": candidate.from_context,
                }
                for candidate in self.candidates
            ],
            "negations": [
                {
                    "intent": candidate.intent,
                    "confidence": candidate.confidence,
                    "matched_pattern": candidate.matched_pattern,
                    "match_type": candidate.match_type,
                    "negation_cue": candidate.negation_cue,
                    "entities": dict(candidate.entities),
                }
                for candidate in self.negations
            ],
            "trace": [step.to_dict() for step in self.trace],
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def explain(self) -> str:
        """Return a concise human-readable explanation of the decision."""
        if not self.trace:
            return "No decision trace is available."

        lines = [f"Decision: {self.status}"]
        if self.intent:
            lines.append(f"Selected intent: {self.intent} ({self.confidence:.4f})")

        for step in self.trace:
            details = step.details
            if step.stage == "pattern" and step.action == "matched":
                lines.append(
                    f"- Matched '{details['pattern']}' for "
                    f"{details['intent']} ({details['match_type']}, "
                    f"similarity={details['similarity']:.4f}, "
                    f"weight={details['weight']:.2f}, "
                    f"confidence={details['confidence']:.4f})"
                )
            elif step.stage == "pattern" and step.action == "rejected":
                lines.append(
                    f"- Rejected '{details['pattern']}' for "
                    f"{details['intent']} (similarity={details['similarity']:.4f}, "
                    f"threshold={details['threshold']:.2f})"
                )
            elif step.stage == "negation" and step.action == "detected":
                lines.append(
                    f"- Negated '{details['pattern']}' for {details['intent']} "
                    f"(cue='{details['cue']}')"
                )
            elif step.stage == "entities" and step.action == "extracted":
                shown = ", ".join(
                    f"{name}={value!r}" for name, value in details["entities"].items()
                )
                lines.append(f"- Entities for {details['intent']}: {shown}")
            elif step.stage == "context" and step.action == "follow_up_started":
                lines.append(f"- Context: trying follow-ups of '{details['intent']}'")
            elif step.stage == "context" and step.action == "follow_up_matched":
                carried = ", ".join(
                    f"{name}={value!r}" for name, value in details["carried_entities"].items()
                ) or "none"
                lines.append(
                    f"- Follow-up of {details['intent']} via '{details['pattern']}'; "
                    f"carried entities: {carried}"
                )
            elif step.stage == "priority" and step.action == "tie_break_applied":
                priorities = ", ".join(
                    f"{item['intent']}={item['priority']}"
                    for item in details["priorities"]
                )
                lines.append(
                    f"- Priority tie-break: {priorities}; selected {details['selected_intent']}"
                )
            elif step.stage == "ranking" and step.action == "candidates_ranked":
                order = ", ".join(
                    f"{item['intent']}={item['confidence']:.4f}"
                    f" (priority={item['priority']})"
                    for item in details["candidates"]
                )
                lines.append(f"- Candidate ranking: {order}")
            elif step.stage == "language" and step.action == "detected":
                lines.append(
                    f"- Language: {details['language']} "
                    f"(confidence={details['confidence']:.2f})"
                )
            elif step.stage == "preprocessing" and step.action == "typos_corrected":
                shown = ", ".join(
                    f"{item['from']} -> {item['to']}" for item in details["corrections"]
                )
                lines.append(f"- Typo correction: {shown}")
            elif step.stage == "classifier" and step.action == "predicted":
                lines.append(
                    f"- Classifier: {details['intent']} "
                    f"(probability={details['probability']:.4f})"
                )
            elif step.stage == "decision":
                lines.append(f"- {details.get('reason', step.action)}")

        return "\n".join(lines)

    def __str__(self) -> str:
        return self.to_json()


@dataclass(frozen=True)
class Segment:
    """One clause of the input and the result of analyzing it."""

    index: int
    text: str
    result: IntentResult

    def to_dict(self) -> Dict[str, Any]:
        result = self.result
        return {
            "index": self.index,
            "text": self.text,
            "status": result.status,
            "intent": result.intent,
            "confidence": result.confidence,
            "matched_pattern": result.matched_pattern,
            "entities": dict(result.entities),
            "follow_up": result.follow_up,
            "negations": [
                {"intent": item.intent, "negation_cue": item.negation_cue}
                for item in result.negations
            ],
        }


@dataclass(frozen=True)
class MultiIntentResult:
    """Result of analyzing a message that may contain several intents.

    ``status`` is ``multi`` (two or more intents resolved), ``resolved`` (one),
    otherwise ``ambiguous``, ``negated`` or ``unknown``. ``segments`` holds
    every clause in order, including those that did not resolve.
    """

    status: str
    segments: Tuple[Segment, ...] = ()

    @property
    def results(self) -> Tuple[IntentResult, ...]:
        """The resolved results, in the order they were said."""
        return tuple(
            segment.result for segment in self.segments
            if segment.result.status == "resolved"
        )

    @property
    def intents(self) -> List[str]:
        """The resolved intent names, in the order they were said."""
        return [result.intent for result in self.results]

    @property
    def negations(self) -> Tuple[Candidate, ...]:
        """Negated matches from every clause."""
        return tuple(
            item for segment in self.segments for item in segment.result.negations
        )

    @property
    def negated(self) -> bool:
        return bool(self.negations)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "intents": self.intents,
            "segments": [segment.to_dict() for segment in self.segments],
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def explain(self) -> str:
        """Return a concise human-readable explanation of every clause."""
        if not self.segments:
            return "No clauses were found."

        lines = [f"Decision: {self.status}"]
        if self.intents:
            lines.append(f"Intents: {', '.join(self.intents)}")

        for segment in self.segments:
            result = segment.result
            line = f"- Clause {segment.index + 1} '{segment.text}': {result.status}"
            if result.intent:
                line += f" -> {result.intent} ({result.confidence:.4f})"
                if result.follow_up:
                    line += " [follow-up]"
            lines.append(line)
            if result.entities:
                shown = ", ".join(
                    f"{name}={value!r}" for name, value in result.entities.items()
                )
                lines.append(f"    entities: {shown}")
            for item in result.negations:
                lines.append(
                    f"    negated: {item.intent} (cue='{item.negation_cue}')"
                )

        return "\n".join(lines)

    def __str__(self) -> str:
        return self.to_json()
