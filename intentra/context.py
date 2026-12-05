"""Conversation context for follow-up messages."""

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, Optional, Tuple

from .result import IntentResult


@dataclass(frozen=True)
class Turn:
    """One analyzed message, as remembered by a :class:`Context`."""

    text: str
    status: str
    intent: Optional[str] = None
    entities: Dict[str, Any] = field(default_factory=dict)
    follow_up: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "status": self.status,
            "intent": self.intent,
            "entities": dict(self.entities),
            "follow_up": self.follow_up,
        }


class Context:
    """Remembers the active intent of one conversation.

    Pass the same ``Context`` to ``analyze()`` / ``analyze_all()`` for every
    message of a conversation. After an intent is resolved it stays *active*
    for the next ``max_turns`` messages; while it is active, a message that
    matches no intent is checked against the intent's ``follow_ups`` patterns,
    and the entities already collected are carried over.

    A context belongs to one conversation. Create one per user or session.
    """

    def __init__(self, max_turns: int = 3, history_size: int = 20) -> None:
        for name, value in (("max_turns", max_turns), ("history_size", history_size)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value < 1:
                raise ValueError(f"{name} must be at least 1")

        self.max_turns = max_turns
        self._intent: Optional[str] = None
        self._entities: Dict[str, Any] = {}
        self._remaining = 0
        self._history: Deque[Turn] = deque(maxlen=history_size)

    @property
    def intent(self) -> Optional[str]:
        """The active intent, or ``None``."""
        return self._intent

    @property
    def entities(self) -> Dict[str, Any]:
        """A copy of the entities collected for the active intent."""
        return dict(self._entities)

    @property
    def history(self) -> Tuple[Turn, ...]:
        """The most recent turns, oldest first."""
        return tuple(self._history)

    def reset(self) -> None:
        """Forget the active intent and the history."""
        self._intent = None
        self._entities = {}
        self._remaining = 0
        self._history.clear()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "intent": self._intent,
            "entities": dict(self._entities),
            "remaining_turns": self._remaining if self._intent else 0,
            "history": [turn.to_dict() for turn in self._history],
        }

    def _record(self, text: str, result: IntentResult) -> None:
        """Update the context with the result of one analyzed message."""
        if result.status == "resolved":
            self._intent = result.intent
            self._entities = dict(result.entities)
            self._remaining = self.max_turns
        elif self._intent is not None:
            self._remaining -= 1
            if self._remaining <= 0:
                self._intent = None
                self._entities = {}
                self._remaining = 0

        self._history.append(
            Turn(
                text=text,
                status=result.status,
                intent=result.intent,
                entities=dict(result.entities),
                follow_up=result.follow_up,
            )
        )
