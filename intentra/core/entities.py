"""Entity and slot extraction.

Patterns may contain slots such as ``call {contact}``. A slot captures words
from the input and returns them as an entity. Slot types:

``{name}`` / ``{name:text}``
    One or more words. A slot at the end of a pattern takes everything up to
    the end of the clause; a slot in the middle takes the fewest words that let
    the rest of the pattern match.
``{name:word}``
    Exactly one word.
``{name:number}``
    One whole number, returned as ``int``.
``{name:<entity>}``
    A value from an entity registered with ``register_entity``. The canonical
    value is returned, whichever synonym was used.
"""

import re
import warnings
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple, Union

from .normalizer import BOUNDARY_WORDS, ParsedText, normalize

BUILTIN_SLOT_TYPES = ("text", "word", "number")

# Longest value (in words) a free-text slot can capture.
MAX_SLOT_WORDS = 20

# Longest digit string converted to an integer.
MAX_NUMBER_DIGITS = 18

# Politeness words dropped from the end of a trailing free-text slot.
TRAILING_FILLERS = frozenset({"please", "pls", "plz", "lütfen"})

_NAME = r"[A-Za-z_][A-Za-z0-9_]*"
_SLOT_RE = re.compile(r"\{\s*(" + _NAME + r")\s*(?::\s*(" + _NAME + r")\s*)?\}")
_NAME_RE = re.compile(r"^" + _NAME + r"$")


@dataclass(frozen=True)
class EntityDefinition:
    name: str
    # (phrase words, canonical value), longest phrase first.
    phrases: Tuple[Tuple[Tuple[str, ...], str], ...]


class EntityRegistry:
    """Named sets of values that slots can be restricted to."""

    def __init__(self) -> None:
        self._entities: Dict[str, EntityDefinition] = {}

    def register(
        self,
        name: str,
        values: Union[Iterable[str], Mapping[str, Iterable[str]]],
    ) -> EntityDefinition:
        if not isinstance(name, str) or not _NAME_RE.match(name.strip()):
            raise ValueError(
                "entity name must be an identifier of letters, digits and underscores"
            )
        name = name.strip()
        if name in BUILTIN_SLOT_TYPES:
            raise ValueError(f"'{name}' is a built-in slot type and cannot be an entity name")

        if isinstance(values, str):
            raise TypeError("entity values must be an iterable or a mapping, not a string")

        if isinstance(values, Mapping):
            items = []
            for canonical, synonyms in values.items():
                if isinstance(synonyms, str):
                    raise TypeError("entity synonyms must be an iterable of strings")
                items.append((canonical, list(synonyms)))
        else:
            items = [(value, []) for value in values]

        mapping: Dict[Tuple[str, ...], str] = {}
        for canonical, synonyms in items:
            if not isinstance(canonical, str) or not canonical.strip():
                raise TypeError("entity values must be non-empty strings")
            canonical = canonical.strip()
            for phrase in [canonical] + list(synonyms):
                if not isinstance(phrase, str):
                    raise TypeError("entity synonyms must be strings")
                words = tuple(normalize(phrase).split())
                if not words:
                    raise ValueError(f"entity value '{phrase}' is empty after normalization")
                if words in mapping and mapping[words] != canonical:
                    raise ValueError(
                        f"'{phrase}' is used for both '{mapping[words]}' and '{canonical}'"
                    )
                mapping[words] = canonical

        if not mapping:
            raise ValueError("an entity must have at least one value")

        definition = EntityDefinition(
            name=name,
            phrases=tuple(sorted(mapping.items(), key=lambda item: (-len(item[0]), item[0]))),
        )
        if name in self._entities:
            warnings.warn(
                f"Entity '{name}' is already registered; its values were replaced "
                "by the new registration.",
                UserWarning,
                stacklevel=3,
            )
        self._entities[name] = definition
        return definition

    def get(self, name: str) -> Optional[EntityDefinition]:
        return self._entities.get(name)

    def __contains__(self, name: str) -> bool:
        return name in self._entities

    def __len__(self) -> int:
        return len(self._entities)


@dataclass(frozen=True)
class Literal:
    word: str


@dataclass(frozen=True)
class Slot:
    name: str
    type: str = "text"


@dataclass(frozen=True)
class PatternTemplate:
    """A pattern split into literal words and slots."""

    elements: Tuple[Union[Literal, Slot], ...]

    @property
    def slots(self) -> Tuple[Slot, ...]:
        return tuple(item for item in self.elements if isinstance(item, Slot))


def parse_template(value: str, entities: EntityRegistry) -> Optional[PatternTemplate]:
    """Parse ``value`` into a template, or return ``None`` if it has no slots."""
    if "{" not in value and "}" not in value:
        return None

    elements: List[Union[Literal, Slot]] = []
    position = 0
    for match in _SLOT_RE.finditer(value):
        _add_literals(value[position:match.start()], elements)
        elements.append(Slot(name=match.group(1), type=match.group(2) or "text"))
        position = match.end()
    _add_literals(value[position:], elements)

    slots = [item for item in elements if isinstance(item, Slot)]
    if not slots:
        raise ValueError(f"malformed slot in pattern '{value}'; use {{name}} or {{name:type}}")

    if not any(isinstance(item, Literal) for item in elements):
        raise ValueError(f"pattern '{value}' needs at least one literal word besides its slots")

    names = [slot.name for slot in slots]
    if len(set(names)) != len(names):
        raise ValueError(f"pattern '{value}' uses the same slot name more than once")

    for slot in slots:
        if slot.type not in BUILTIN_SLOT_TYPES and slot.type not in entities:
            raise ValueError(
                f"unknown slot type '{slot.type}' in pattern '{value}'; use text, word, "
                "number, or register the entity with register_entity() first"
            )

    for current, following in zip(elements, elements[1:]):
        if (
            isinstance(current, Slot)
            and current.type == "text"
            and isinstance(following, Slot)
        ):
            raise ValueError(
                f"in pattern '{value}', a free-text slot cannot be directly followed by "
                "another slot; put a word between them or use {name:word}"
            )

    return PatternTemplate(elements=tuple(elements))


def _add_literals(text: str, elements: List[Union[Literal, Slot]]) -> None:
    if "{" in text or "}" in text:
        raise ValueError(f"malformed slot near '{text.strip()}'; use {{name}} or {{name:type}}")
    for word in normalize(text).split():
        elements.append(Literal(word=word))


@dataclass(frozen=True)
class TemplateMatch:
    start: int
    end: int
    values: Dict[str, Any]


def match_template(
    template: PatternTemplate,
    parsed: ParsedText,
    entities: EntityRegistry,
) -> List[TemplateMatch]:
    """Find every place where ``template`` matches, with its slot values."""
    words = parsed.words
    count = len(words)
    boundaries = parsed.boundaries
    elements = template.elements
    last = len(elements) - 1

    def can_take(index: int, position: int, start: int) -> bool:
        """Whether word ``index`` may extend a slot that began at ``position``."""
        if words[index] in BOUNDARY_WORDS:
            return False
        if index in boundaries:
            # A clause break is only harmless right where the match starts.
            return index == position == start
        return True

    def candidates(slot: Slot, element_index: int, position: int, start: int):
        if position >= count:
            return
        if not can_take(position, position, start):
            return

        if slot.type == "word":
            yield position + 1, parsed.span_text(position, position + 1)

        elif slot.type == "number":
            word = words[position]
            if word.isdecimal() and len(word) <= MAX_NUMBER_DIGITS:
                yield position + 1, int(word)

        elif slot.type == "text":
            limit = position + 1
            while (
                limit < count
                and limit - position < MAX_SLOT_WORDS
                and can_take(limit, position, start)
            ):
                limit += 1

            if element_index == last:
                end = limit
                while end > position and words[end - 1] in TRAILING_FILLERS:
                    end -= 1
                if end > position:
                    yield end, parsed.span_text(position, end)
            else:
                for end in range(position + 1, limit + 1):
                    yield end, parsed.span_text(position, end)

        else:
            definition = entities.get(slot.type)
            if definition is None:
                return
            for phrase, canonical in definition.phrases:
                end = position + len(phrase)
                if end > count or tuple(words[position:end]) != phrase:
                    continue
                if not all(can_take(i, position, start) for i in range(position, end)):
                    continue
                yield end, canonical

    def attempt(element_index: int, position: int, start: int, values: Dict[str, Any]):
        if element_index == len(elements):
            return position, values

        element = elements[element_index]
        if isinstance(element, Literal):
            if position < count and words[position] == element.word:
                return attempt(element_index + 1, position + 1, start, values)
            return None

        for end, value in candidates(element, element_index, position, start):
            result = attempt(element_index + 1, end, start, {**values, element.name: value})
            if result is not None:
                return result
        return None

    matches = []
    for start in range(count):
        result = attempt(0, start, start, {})
        if result is not None:
            matches.append(TemplateMatch(start=start, end=result[0], values=result[1]))
    return matches
