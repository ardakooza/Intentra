"""In-memory intent registry with weighted patterns and intent priority."""

import warnings
from dataclasses import dataclass
from typing import Dict, Iterable, List, Union

from .normalizer import normalize


@dataclass(frozen=True)
class PatternDefinition:
    value: str
    weight: float = 1.0


@dataclass(frozen=True)
class IntentDefinition:
    name: str
    patterns: tuple[PatternDefinition, ...]
    priority: int = 0


class IntentRegistry:
    def __init__(self) -> None:
        self._intents: Dict[str, IntentDefinition] = {}

    def register(
        self,
        name: str,
        patterns: Iterable[Union[str, dict]],
        priority: int = 0,
    ) -> IntentDefinition:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("intent name must be a non-empty string")

        if isinstance(patterns, str):
            raise TypeError("patterns must be an iterable, not a string")

        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError("priority must be an integer")

        cleaned: List[PatternDefinition] = []
        for pattern in patterns:
            if isinstance(pattern, str):
                value = pattern.strip()
                weight = 1.0
            elif isinstance(pattern, dict):
                value = pattern.get("value")
                weight = pattern.get("weight", 1.0)
                if not isinstance(value, str):
                    raise TypeError("pattern 'value' must be a string")
                if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                    raise TypeError("pattern 'weight' must be a number")
                weight = float(weight)
                if not 0.0 <= weight <= 1.0:
                    raise ValueError("pattern weight must be between 0.0 and 1.0")
                value = value.strip()
            else:
                raise TypeError("each pattern must be a string or a pattern dictionary")

            if normalize(value):
                cleaned.append(PatternDefinition(value=value, weight=float(weight)))

        if not cleaned:
            raise ValueError("an intent must have at least one non-empty pattern")

        definition = IntentDefinition(
            name=name.strip(),
            patterns=tuple(cleaned),
            priority=priority,
        )
        if definition.name in self._intents:
            warnings.warn(
                f"Intent '{definition.name}' is already registered; its patterns "
                "and priority were replaced by the new registration.",
                UserWarning,
                stacklevel=3,
            )
        self._intents[definition.name] = definition
        return definition

    def all(self) -> tuple[IntentDefinition, ...]:
        return tuple(self._intents.values())

    def __len__(self) -> int:
        return len(self._intents)
