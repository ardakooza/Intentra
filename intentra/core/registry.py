"""In-memory intent registry with weighted patterns and intent priority."""

import warnings
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Union

from .entities import EntityRegistry, PatternTemplate, parse_template
from .normalizer import normalize


@dataclass(frozen=True)
class PatternDefinition:
    value: str
    weight: float = 1.0
    template: Optional[PatternTemplate] = None


@dataclass(frozen=True)
class IntentDefinition:
    name: str
    patterns: tuple[PatternDefinition, ...]
    priority: int = 0
    follow_ups: tuple[PatternDefinition, ...] = ()
    group: Optional[str] = None


class IntentRegistry:
    def __init__(self, entities: Optional[EntityRegistry] = None) -> None:
        self._intents: Dict[str, IntentDefinition] = {}
        self.entities = entities if entities is not None else EntityRegistry()

    def _clean_patterns(self, patterns: Iterable[Union[str, dict]]) -> List[PatternDefinition]:
        if isinstance(patterns, str):
            raise TypeError("patterns must be an iterable, not a string")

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

            template = parse_template(value, self.entities)
            if template is not None or normalize(value):
                cleaned.append(
                    PatternDefinition(value=value, weight=float(weight), template=template)
                )
        return cleaned

    def register(
        self,
        name: str,
        patterns: Iterable[Union[str, dict]],
        priority: int = 0,
        follow_ups: Optional[Iterable[Union[str, dict]]] = None,
        group: Optional[str] = None,
    ) -> IntentDefinition:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("intent name must be a non-empty string")

        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError("priority must be an integer")

        if group is not None and (not isinstance(group, str) or not group.strip()):
            raise ValueError("group must be a non-empty string or None")

        cleaned = self._clean_patterns(patterns)
        if not cleaned:
            raise ValueError("an intent must have at least one non-empty pattern")

        cleaned_follow_ups = (
            self._clean_patterns(follow_ups) if follow_ups is not None else []
        )

        definition = IntentDefinition(
            name=name.strip(),
            patterns=tuple(cleaned),
            priority=priority,
            follow_ups=tuple(cleaned_follow_ups),
            group=group.strip() if group is not None else None,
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

    def follow_up_definition(self, name: str) -> Optional[IntentDefinition]:
        """The follow-up patterns of ``name`` as an intent definition, if any."""
        definition = self._intents.get(name)
        if definition is None or not definition.follow_ups:
            return None
        return IntentDefinition(
            name=definition.name,
            patterns=definition.follow_ups,
            priority=definition.priority,
        )

    def all(self) -> tuple[IntentDefinition, ...]:
        return tuple(self._intents.values())

    def get(self, name: str) -> Optional[IntentDefinition]:
        return self._intents.get(name)

    def groups(self) -> Dict[str, tuple]:
        """Group name -> intent names, in registration order."""
        result: Dict[str, list] = {}
        for definition in self._intents.values():
            if definition.group is not None:
                result.setdefault(definition.group, []).append(definition.name)
        return {name: tuple(items) for name, items in result.items()}

    def entity_words(self) -> frozenset:
        """Words of the values of every entity that a pattern slot uses."""
        used = set()
        for definition in self._intents.values():
            for pattern in tuple(definition.patterns) + tuple(definition.follow_ups):
                if pattern.template is not None:
                    used.update(slot.type for slot in pattern.template.slots)
        words = set()
        for name in used:
            entity = self.entities.get(name)
            if entity is not None:
                for phrase, _canonical in entity.phrases:
                    words.update(phrase)
        return frozenset(words)

    def vocabulary_patterns(self) -> List[str]:
        """Every pattern string (including follow-ups), for typo correction."""
        return [
            pattern.value
            for definition in self._intents.values()
            for pattern in tuple(definition.patterns) + tuple(definition.follow_ups)
        ]

    def __len__(self) -> int:
        return len(self._intents)
