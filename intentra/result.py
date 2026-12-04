"""Stable, JSON-compatible analysis result with decision trace."""

import json
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from .core.decision import Candidate, TraceStep


@dataclass(frozen=True)
class IntentResult:
    status: str
    intent: Optional[str] = None
    confidence: float = 0.0
    matched_pattern: Optional[str] = None
    candidates: Tuple[Candidate, ...] = ()
    trace: Tuple[TraceStep, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "intent": self.intent,
            "confidence": self.confidence,
            "matched_pattern": self.matched_pattern,
            "candidates": [
                {
                    "intent": candidate.intent,
                    "confidence": candidate.confidence,
                    "matched_pattern": candidate.matched_pattern,
                    "match_type": candidate.match_type,
                    "priority": candidate.priority,
                }
                for candidate in self.candidates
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
            elif step.stage == "decision":
                lines.append(f"- {details.get('reason', step.action)}")

        return "\n".join(lines)

    def __str__(self) -> str:
        return self.to_json()
